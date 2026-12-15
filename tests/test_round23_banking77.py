"""Offline protocol tests for Round 23 BANKING77."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "banking77"))
sys.path.insert(0, str(ROOT))

from data import (  # noqa: E402
    assert_split_allowed,
    build_dataset_bundle,
    check_split_disjoint,
    load_banking77_split,
    sample_classes,
    text_key,
)
from label_mapping import build_label_view, business_rule_remap, parse_prediction  # noqa: E402
from run_round23 import apply_smoke, make_job_list, run  # noqa: E402
from shard_protocol import (  # noqa: E402
    check_query_leakage,
    pair_public_private_shards,
    select_demos,
)
from teacher_inference import MockIntentScorer, build_prompt  # noqa: E402
from analyze_round23 import run_analysis  # noqa: E402


def fake_bundle_rows(n_classes=6, per_class=30):
    names = [f"intent_{i}" for i in range(77)]
    rows = []
    index = 0
    for label in range(n_classes):
        for i in range(per_class):
            rows.append({
                "id": f"train_{index}",
                "text": f"class {label} message {i} unique {index}",
                "label": label,
                "label_name": names[label],
                "source_index": index,
            })
            index += 1
    return rows, names


class Round23Banking77Test(unittest.TestCase):
    def test_class_sample_is_seed_fixed_not_performance_based(self):
        names = [f"c{i}" for i in range(77)]
        a = sample_classes(names, 10, 42)
        b = sample_classes(names, 10, 42)
        c = sample_classes(names, 10, 43)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 10)

    def test_official_test_split_is_rejected_before_download(self):
        with self.assertRaises(ValueError):
            assert_split_allowed("test")
        with self.assertRaises(ValueError):
            load_banking77_split("test")

    def test_loader_never_requests_test(self):
        calls = []

        class FakeSplit(list):
            features = {"label": type("L", (), {"names": [f"c{i}" for i in range(3)]})()}

        def fake_load(name, split=None):
            calls.append((name, split))
            if split == "test":
                raise AssertionError("test split must not be requested")
            data = FakeSplit([
                {"text": "hello card", "label": 0},
                {"text": "need cash", "label": 1},
                {"text": "hello card", "label": 0},
            ])
            return data

        with patch("datasets.load_dataset", side_effect=fake_load):
            from data import load_banking77_train_only
            rows, names, stats = load_banking77_train_only()
        self.assertEqual(calls, [("PolyAI/banking77", "train")])
        self.assertEqual(len(rows), 2)
        self.assertFalse(stats["test_split_opened"])
        self.assertEqual(stats["duplicate_texts_removed"], 1)

    def test_opaque_mapping_is_reproducible_and_parse_is_strict(self):
        left = build_label_view([f"intent_{i}" for i in range(5)], seed=42)
        right = build_label_view([f"intent_{i}" for i in range(5)], seed=42)
        other = build_label_view([f"intent_{i}" for i in range(5)], seed=43)
        self.assertEqual(left.codes, right.codes)
        self.assertNotEqual(left.codes, other.codes)
        self.assertTrue(all(code.startswith("CODE_") for code in left.codes))
        label, invalid = parse_prediction(left.names[2], left, "natural")
        self.assertEqual(label, 2)
        self.assertFalse(invalid)
        label, invalid = parse_prediction("not-a-label", left, "natural")
        self.assertIsNone(label)
        self.assertTrue(invalid)

    def test_business_rule_remap_is_reproducible(self):
        left = business_rule_remap(10, 0.25, 42)
        right = business_rule_remap(10, 0.25, 42)
        self.assertEqual(left, right)
        self.assertGreater(left["actual_fraction_changed"], 0)
        self.assertTrue(left["bijective"])

    def test_shards_are_disjoint_paired_and_query_safe(self):
        rows, names = fake_bundle_rows()
        bundle = build_dataset_bundle(
            n_classes=6, n_queries=12, seed=0, class_sample_seed=0, pilot=True,
            rows=rows, all_names=names[:6] + [f"unused_{i}" for i in range(71)],
        )
        # pilot samples 6 classes from the provided 77 names; rebuild with exact names.
        bundle = build_dataset_bundle(
            n_classes=6, n_queries=12, seed=0, class_sample_seed=0, pilot=False,
            rows=rows, all_names=names[:6],
        )
        check_split_disjoint(
            bundle["splits"]["queries"],
            bundle["splits"]["public_pool"],
            bundle["splits"]["private_pool"],
        )
        shards = pair_public_private_shards(
            bundle["splits"]["public_pool"],
            bundle["splits"]["private_pool"],
            teacher_count=4,
            demos_per_teacher=4,
            seed=0,
        )
        public_ids = [item for group in shards["public"]["groups"] for item in group]
        private_ids = [item for group in shards["private"]["groups"] for item in group]
        self.assertEqual(len(public_ids), len(set(public_ids)))
        self.assertEqual(len(private_ids), len(set(private_ids)))
        self.assertFalse(set(public_ids) & set(private_ids))
        check_query_leakage(bundle["splits"]["queries"], shards)
        ids = select_demos(
            shards["public"]["groups"][0], shards["public"]["records"], 4,
            seed=1, query_text="hello",
        )
        self.assertTrue(set(ids).issubset(set(shards["public"]["groups"][0])))
        with self.assertRaises(ValueError):
            select_demos(
                shards["public"]["groups"][0], shards["public"]["records"], 4,
                seed=1, query_text="hello", query_label=0,
            )
        self.assertNotEqual(text_key("HELLO"), "")

    def test_smoke_overrides_and_jobs(self):
        config = {
            "queries": 100, "teachers": 8, "n_classes": 10,
            "settings": ["A", "B", "C", "D"],
            "c_public_per_class": [1, 2, 4],
            "d_rule_fractions": [0.10, 0.25, 0.50],
            "smoke": {"queries": 4, "teachers": 4},
        }
        smoke = apply_smoke(config)
        self.assertEqual(smoke["queries"], 4)
        self.assertEqual(smoke["teachers"], 4)
        jobs = make_job_list(config)
        self.assertEqual(len(jobs), 1 + 1 + 3 + 3)

    def test_mocked_smoke_pipeline_without_gpu(self):
        rows, names = fake_bundle_rows(n_classes=4, per_class=40)
        config = {
            "round": 23,
            "pilot": False,
            "n_classes": 4,
            "class_sample_seed": 42,
            "queries": 4,
            "teachers": 4,
            "demos_per_teacher": 4,
            "seed": 42,
            "bootstrap": 50,
            "model": "/unused",
            "device": "cpu",
            "batch_size": 2,
            "max_input_tokens": 4096,
            "max_new_tokens": 8,
            "length_normalize": True,
            "demo_selection": "balanced_random",
            "generation_control": True,
            "settings": ["A", "B"],
            "c_public_per_class": [1],
            "d_rule_fractions": [0.25],
            "primary_aggregation": "majority_voting",
            "output": "unused",
            "smoke": True,
            "mock_inference": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            args = type("Args", (), {
                "smoke": False,
                "smoke_test": False,
                "seed": 42,
                "mock_inference": True,
                "output": output,
                "batch_size": 2,
                "device": "cpu",
                "resume": True,
                "skip_analyze": True,
            })()
            with patch("run_round23.build_dataset_bundle") as mocked:
                bundle = build_dataset_bundle(
                    n_classes=4, n_queries=4, seed=42, class_sample_seed=42,
                    pilot=False, rows=rows, all_names=names[:4],
                )
                mocked.return_value = bundle
                run(config, args)
                run(config, args)  # resume path
            summary = run_analysis(output, bootstrap_n=40, seed=42)
            self.assertTrue((output / "progress.json").is_file())
            progress = json.loads((output / "progress.json").read_text())
            self.assertEqual(progress["status"], "inference_complete")
            self.assertGreaterEqual(len(progress["completed"]), 8)
            self.assertTrue((output / "summary.json").is_file())
            self.assertIn("A:natural", summary["settings"])
            prompt = build_prompt("hello", [], ["a", "b"], "natural")
            self.assertIn("Allowed labels", prompt)
            scorer = MockIntentScorer()
            view_names = ["a", "b"]
            result = scorer.classify(
                "hello", [], view_names, "natural", 2,
                lambda text: (0, False),
            )
            self.assertIn(result.label_id, (0, 1))


if __name__ == "__main__":
    unittest.main()
