import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samsum"))

from analyze_round22_retrieval import (  # noqa: E402
    method_name,
    mix_teachers,
    run_analysis,
    world_average,
)
from retrieval_methods import METHODS, check_selection, dialogue_key, fixed_worlds  # noqa: E402
from run_round22_retrieval import (  # noqa: E402
    DEV_QUERY_LIMIT,
    PRIMARY_AGGREGATION,
    PRIMARY_RETRIEVAL,
    SETTING_SPEC,
    bertscore_cache_path,
    build_config,
    build_setting_corpora,
    embedding_cache_path,
    load_dialogsum_split,
    load_samsum_dev,
    make_prompt,
    parse_args,
    prompt_contains_reference,
    read_jsonl_prefix,
    retrieve_query,
    retrieval_cache_path,
    text_cache_path,
    write_json,
)


def fake_rows(prefix, count, start=0):
    return [
        {
            "id": f"{prefix}_{index}",
            "dialogue": f"{prefix} dialogue {index} about topic {index % 7}",
            "summary": f"{prefix} summary {index}",
            "source_index": index,
        }
        for index in range(start, start + count)
    ]


def unit_vectors(count, dim, seed):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(count, dim))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return values.astype(np.float64)


class FakeEncoder:
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True,
               show_progress_bar=False, batch_size=64):
        rows = []
        for text in texts:
            seed = abs(hash(text)) % (2**32)
            vector = unit_vectors(1, 8, seed)[0]
            rows.append(vector)
        return np.stack(rows)


class Round22ProtocolTest(unittest.TestCase):
    def test_samsum_dev_prefix_does_not_read_later_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            lines = [
                json.dumps({"dialogue": f"dev dialogue {index}", "summary": f"sum {index}"})
                for index in range(40)
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            prefix = read_jsonl_prefix(path, 32)
            self.assertEqual(len(prefix), 32)
            self.assertEqual(prefix[-1]["dialogue"], "dev dialogue 31")
            rows = load_samsum_dev(path, 32)
            self.assertEqual([row["id"] for row in rows], [f"samsum_dev_{i}" for i in range(32)])
            self.assertEqual(rows[-1]["dialogue"], "dev dialogue 31")
            with self.assertRaises(ValueError):
                load_samsum_dev(path, DEV_QUERY_LIMIT + 1)

    def test_dialogsum_test_split_is_rejected(self):
        with self.assertRaises(ValueError):
            load_dialogsum_split("test")

    def test_dialogsum_loader_never_requests_test(self):
        calls = []

        def fake_load(name, split=None):
            calls.append((name, split))
            if split == "test":
                raise AssertionError("DialogSum test split must stay closed.")
            return [{
                "id": f"{split}_0",
                "dialogue": "hello there",
                "summary": "greeting",
            }]

        with patch("datasets.load_dataset", side_effect=fake_load):
            rows = load_dialogsum_split("validation")
        self.assertEqual(calls, [("knkarthick/dialogsum", "validation")])
        self.assertEqual(rows[0]["id"], "validation_0")

    def test_prompts_omit_the_query_reference(self):
        examples = [{"dialogue": "A: hi", "summary": "A greets B."}]
        prompt = make_prompt("A: how are you?", examples, use_format=False)
        self.assertFalse(prompt_contains_reference(prompt, "They discuss health."))
        self.assertIn("A greets B.", prompt)
        dialog_prompt = make_prompt("#Person1#: hi", examples, use_format=True)
        self.assertIn("#Person1#", dialog_prompt)
        self.assertNotIn("They discuss health.", dialog_prompt)

    def test_setting_a_shards_are_disjoint_and_exclude_eval(self):
        args = SimpleNamespace(teachers=8, shard_size=64, shots=4, seed=42)
        eval_rows = fake_rows("samsum_dev", 2)
        train = fake_rows("samsum_train", 8 * 64 * 2 + 8)
        train.append({
            "id": "leak",
            "dialogue": eval_rows[0]["dialogue"],
            "summary": "should be removed",
            "source_index": 9999,
        })
        corpora = {"samsum_train": train, "samsum_dev": eval_rows}
        data = build_setting_corpora("A", corpora, eval_rows, args)
        private_ids = [item for group in data["private_groups"].groups for item in group]
        public_ids = [item for group in data["public_groups"].groups for item in group]
        self.assertEqual(len(private_ids), 512)
        self.assertEqual(len(set(private_ids) & set(public_ids)), 0)
        self.assertTrue(set(data["pool_ids"]).isdisjoint(private_ids + public_ids))
        self.assertNotIn("leak", private_ids + public_ids + data["pool_ids"])
        forbidden = {dialogue_key(row["dialogue"]) for row in eval_rows}
        for record_id in private_ids + public_ids + data["pool_ids"]:
            record = data["private_records"][record_id]
            self.assertNotIn(dialogue_key(record["dialogue"]), forbidden)

    def test_retrieval_stays_inside_fixed_shards(self):
        args = SimpleNamespace(teachers=8, shard_size=64, shots=4, seed=42)
        eval_rows = fake_rows("samsum_dev", 1)
        train = fake_rows("samsum_train", 8 * 64 * 2 + 8)
        data = build_setting_corpora(
            "A", {"samsum_train": train, "samsum_dev": eval_rows}, eval_rows, args
        )
        encoder = FakeEncoder()
        private_vectors = {
            item: encoder.encode([data["private_records"][item]["dialogue"]])[0]
            for group in data["private_groups"].groups for item in group
        }
        public_vectors = {
            item: encoder.encode([data["public_records"][item]["dialogue"]])[0]
            for group in data["public_groups"].groups for item in group
        }
        from run_round22_retrieval import build_shard_indexes

        data["private_indexes"] = build_shard_indexes(
            data["private_groups"], data["private_records"], private_vectors
        )
        data["public_indexes"] = build_shard_indexes(
            data["public_groups"], data["public_records"], public_vectors
        )
        query_vector = encoder.encode([eval_rows[0]["dialogue"]])[0]
        payload = retrieve_query(data, eval_rows[0], query_vector, args, "A", 0)
        self.assertFalse(payload["retrieval_uses_reference"])
        self.assertFalse(payload["retrieval_uses_summary"])
        self.assertNotIn("summary", payload)
        self.assertNotIn(eval_rows[0]["summary"], json.dumps(payload))
        for side, groups in (
            ("private", data["private_groups"]),
            ("public", data["public_groups"]),
        ):
            for teacher, group in enumerate(groups.groups):
                for method in METHODS:
                    ids = payload[side][str(teacher)][method]["ids"]
                    check_selection(ids, group, shots=4)
                    with self.assertRaises(ValueError):
                        check_selection(ids + ["outside"], group, shots=4)

    def test_fixed_worlds_cover_requested_ratios(self):
        worlds = fixed_worlds()
        self.assertEqual(set(worlds), {"0", "25", "50", "75", "100"})
        self.assertEqual(len(worlds["0"]), 1)
        self.assertEqual(len(worlds["25"]), 28)
        self.assertEqual(len(worlds["50"]), 70)
        self.assertEqual(len(worlds["75"]), 28)
        self.assertEqual(len(worlds["100"]), 1)
        for ratio, masks in worlds.items():
            expected = int(ratio) * 8 // 100
            self.assertTrue(all(sum(mask) == expected for mask in masks))

    def test_replacement_worlds_reuse_private_and_public_teachers(self):
        private = np.eye(8, 4)
        public = np.flip(np.eye(8, 4), axis=0)
        mixed = mix_teachers([1, 0, 1, 0, 1, 0, 1, 0], private, public)
        np.testing.assert_array_equal(mixed[0], private[0])
        np.testing.assert_array_equal(mixed[1], public[1])
        candidates = unit_vectors(5, 4, 3)
        utilities_private = np.linspace(0.1, 0.9, 40).reshape(8, 5)
        utilities_public = np.linspace(0.9, 0.1, 40).reshape(8, 5)
        rouge = np.arange(15, dtype=np.float64).reshape(5, 3)
        bert = np.linspace(0.2, 0.6, 5)
        averaged = world_average(
            fixed_worlds()["0"],
            "majority_voting",
            private,
            public,
            candidates,
            utilities_private,
            utilities_public,
            rouge,
            bert,
        )
        public_only = world_average(
            [[0] * 8],
            "majority_voting",
            private,
            public,
            candidates,
            utilities_private,
            utilities_public,
            rouge,
            bert,
        )
        self.assertEqual(averaged["rougeL"], public_only["rougeL"])
        self.assertEqual(averaged["worlds"], 1)

    def test_smoke_defaults_keep_full_candidate_pool(self):
        args = parse_args(["--smoke", "--output", "outputs/samsum/round22_smoke"])
        self.assertEqual(args.queries, 2)
        self.assertEqual(args.candidates, 100)
        self.assertEqual(args.teachers, 8)
        self.assertEqual(args.shard_size, 64)
        self.assertEqual(args.shots, 4)
        self.assertEqual(args.seed, 42)
        config = build_config(args)
        self.assertTrue(config["smoke"])
        self.assertTrue(config["smoke_keeps_full_candidate_pool"])
        self.assertFalse(config["dialogsum_test_opened"])
        self.assertEqual(config["samsum_dev_indices"], [0, 1])
        self.assertEqual(
            config["primary_comparison"]["left"],
            method_name("private", PRIMARY_RETRIEVAL, PRIMARY_AGGREGATION),
        )

    def test_setting_specs_match_the_protocol(self):
        self.assertEqual(SETTING_SPEC["A"]["eval_corpus"], "samsum_dev")
        self.assertEqual(SETTING_SPEC["B"]["private_corpus"], "dialogsum_train")
        self.assertEqual(SETTING_SPEC["B"]["public_corpus"], "samsum_train")
        self.assertTrue(SETTING_SPEC["B"]["use_format"])
        self.assertEqual(SETTING_SPEC["C"]["public_corpus"], "dialogsum_train")
        self.assertFalse(SETTING_SPEC["C"]["use_format"])


class Round22AnalysisTest(unittest.TestCase):
    def _write_synthetic_cache(self, output: Path, queries=2, candidates=4):
        teachers = 8
        config = {
            "round": 22,
            "encoder": "synthetic",
            "encoder_device": "cpu",
            "bertscore_device": "cpu",
            "bertscore_batch": 8,
            "queries": queries,
            "teachers": teachers,
            "shard_size": 4,
            "shots": 2,
            "candidates": candidates,
            "seed": 42,
            "bootstrap": 40,
            "settings": ["A"],
        }
        write_json(output / "config.json", config)
        private_groups = [[f"p{teacher}_{slot}" for slot in range(4)] for teacher in range(teachers)]
        public_groups = [[f"u{teacher}_{slot}" for slot in range(4)] for teacher in range(teachers)]
        write_json(output / "manifests" / "A_private_groups.json", {
            "version": 1,
            "groups": private_groups,
            "dataset_fingerprint": "private",
            "seed": 42,
            "group_size": 4,
        })
        write_json(output / "manifests" / "A_public_groups.json", {
            "version": 1,
            "groups": public_groups,
            "dataset_fingerprint": "public",
            "seed": 42,
            "group_size": 4,
        })
        pool_ids = ["pool_0", "pool_1"]
        write_json(output / "manifests" / "A_public_pool.json", {"ids": pool_ids})
        write_json(output / "compute_cost.json", {"llama_generation_performed": False})

        for query_index in range(queries):
            retrieval = {
                "setting": "A",
                "query_index": query_index,
                "query_id": f"samsum_dev_{query_index}",
                "retrieval_uses_reference": False,
                "retrieval_uses_summary": False,
                "public_fewshot_ids": pool_ids,
                "private": {},
                "public": {},
            }
            for side, groups in (("private", private_groups), ("public", public_groups)):
                retrieval[side] = {}
                for teacher, group in enumerate(groups):
                    retrieval[side][str(teacher)] = {
                        method: {"ids": group[:2], "cosines": [0.9, 0.8]}
                        for method in METHODS
                    }
            write_json(retrieval_cache_path(output, "A", query_index), retrieval)
            record = {
                "setting": "A",
                "query_index": query_index,
                "query_id": f"samsum_dev_{query_index}",
                "dialogue": f"query dialogue {query_index}",
                "reference": f"reference summary {query_index}",
                "zero_shot": f"zero shot {query_index}",
                "candidates": [
                    f"candidate {query_index} {index} reference summary {query_index}"
                    if index == 0 else f"candidate {query_index} {index}"
                    for index in range(candidates)
                ],
                "public_fewshot_ids": pool_ids,
                "teachers": {
                    side: {
                        method: [
                            f"{side} {method} teacher {teacher} query {query_index}"
                            for teacher in range(teachers)
                        ]
                        for method in METHODS
                    }
                    for side in ("private", "public")
                },
            }
            write_json(text_cache_path(output, "A", query_index), record)
            arrays = {
                "zero": unit_vectors(1, 6, 10 + query_index)[0].astype(np.float32),
                "candidates": unit_vectors(candidates, 6, 20 + query_index).astype(np.float32),
            }
            for side in ("private", "public"):
                for method in METHODS:
                    arrays[f"{side}_{method}"] = unit_vectors(
                        teachers, 6, hash((side, method, query_index)) % 1000
                    ).astype(np.float32)
            path = embedding_cache_path(output, "A", query_index)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, fingerprint=np.asarray("synthetic"), **arrays)

            bert_arrays = {
                "candidate_reference": np.linspace(0.2, 0.8, candidates).astype(np.float32),
                "direct_reference": np.linspace(
                    0.1, 0.7, 1 + 2 * len(METHODS) * teachers
                ).astype(np.float32),
            }
            for side in ("private", "public"):
                for method in METHODS:
                    bert_arrays[f"{side}_{method}"] = np.linspace(
                        0.05, 0.95, teachers * candidates
                    ).reshape(teachers, candidates).astype(np.float32)
            bert_path = bertscore_cache_path(output, "A", query_index)
            bert_path.parent.mkdir(parents=True, exist_ok=True)
            # Analysis recomputes the fingerprint from texts, so write through
            # the same helper after constructing a matching cache.
            from run_round22_retrieval import json_digest

            fingerprint = json_digest([
                record["zero_shot"],
                record["candidates"],
                record["teachers"],
                record["reference"],
            ])
            np.savez_compressed(bert_path, fingerprint=np.asarray(fingerprint), **bert_arrays)
            embed_fingerprint = json_digest([
                [record["zero_shot"]] + record["candidates"]
                + [
                    text
                    for side in ("private", "public")
                    for method in METHODS
                    for text in record["teachers"][side][method]
                ],
                "synthetic",
            ])
            np.savez_compressed(
                path, fingerprint=np.asarray(embed_fingerprint), **arrays
            )

    def test_analysis_recomputes_from_caches_without_llama(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self._write_synthetic_cache(output)
            summary = run_analysis(output, bootstrap=40, seed=42)
            self.assertFalse(summary["llama_generation_performed_by_analysis"])
            self.assertTrue((output / "summary.json").is_file())
            self.assertTrue((output / "aggregation_results.csv").is_file())
            self.assertTrue((output / "retrieval_statistics.csv").is_file())
            self.assertTrue((output / "teacher_quality.csv").is_file())
            self.assertTrue((output / "factorial_analysis.csv").is_file())
            self.assertTrue((output / "replacement_world_results.csv").is_file())
            self.assertTrue((output / "statistical_comparison.csv").is_file())
            self.assertTrue((output / "table.md").is_file())
            primary = summary["settings"]["A"]["primary"]
            self.assertEqual(primary["method"], "private_dense_majority_voting")
            self.assertEqual(primary["baseline"], "public_dense_majority_voting")
            self.assertEqual(primary["queries"], 2)
            worlds = (output / "replacement_world_results.csv").read_text(encoding="utf-8")
            self.assertIn("private_ratio", worlds)
            self.assertIn("50", worlds)

    def test_analysis_does_not_import_or_call_generator(self):
        import analyze_round22_retrieval as analyze

        self.assertFalse(hasattr(analyze, "Generator"))
        source = Path(analyze.__file__).read_text(encoding="utf-8")
        self.assertNotIn("Generator(", source)


if __name__ == "__main__":
    unittest.main()
