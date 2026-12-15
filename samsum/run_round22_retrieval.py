"""Round 22: retrieval utility inside fixed teacher corpus shards.

Reproduction commands (from the repository root):

    /home/sleep/miniforge3/envs/tianyu/bin/python \\
      samsum/run_round22_retrieval.py --smoke \\
      --output outputs/samsum/round22_smoke

    /home/sleep/miniforge3/envs/tianyu/bin/python \\
      samsum/run_round22_retrieval.py \\
      --output outputs/samsum/round22

Smoke uses 2 queries and still generates the full 100-candidate pool so
aggregation and cache schemas match the 32-query pilot.  This round does
not run PAC/DP and never opens DialogSum test or SAMSum indices beyond
the development prefix 0..31.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from .fixed_teacher_groups import (
        FixedTeacherGroups,
        canonical_fingerprint,
    )
    from .retrieval_methods import (
        METHODS,
        ShardIndex,
        check_selection,
        check_shards,
        dialogue_key,
        fixed_worlds,
    )
    from .run_samsum_table4_llama31 import Generator
except ImportError:
    from fixed_teacher_groups import (
        FixedTeacherGroups,
        canonical_fingerprint,
    )
    from retrieval_methods import (
        METHODS,
        ShardIndex,
        check_selection,
        check_shards,
        dialogue_key,
        fixed_worlds,
    )
    from run_samsum_table4_llama31 import Generator


DEFAULT_MODEL = "/home/sleep/Fzshuo/models/Llama-3.1-8B-Instruct"
DEFAULT_ENCODER = (
    "/home/sleep/.cache/huggingface/hub/"
    "models--sentence-transformers--all-MiniLM-L6-v2/"
    "snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
DEFAULT_SAMSUM_TRAIN = Path("/home/sleep/tianyu/DP-ICL/data/samsum/train.jsonl")
DEFAULT_SAMSUM_DEV = Path("/home/sleep/tianyu/DP-ICL/data/samsum/test.jsonl")
DEFAULT_OUTPUT = Path("outputs/samsum/round22")
DEV_QUERY_LIMIT = 32
SETTINGS = ("A", "B", "C")
SIDES = ("private", "public")
AGGREGATIONS = ("mean_embedding", "majority_voting", "bertscore_mbr")
PRIMARY_RETRIEVAL = "dense"
PRIMARY_AGGREGATION = "majority_voting"
FORMAT_RULE = (
    "Use the dialogue's speaker labels, such as #Person1# and #Person2#, "
    "when referring to the speakers. Write a concise third-person summary "
    "that preserves the key actions and outcomes."
)
SETTING_SPEC = {
    "A": {
        "name": "same_domain_samsum",
        "private_corpus": "samsum_train",
        "public_corpus": "samsum_train",
        "eval_corpus": "samsum_dev",
        "use_format": False,
    },
    "B": {
        "name": "dialogsum_private_samsum_public",
        "private_corpus": "dialogsum_train",
        "public_corpus": "samsum_train",
        "eval_corpus": "dialogsum_dev",
        "use_format": True,
    },
    "C": {
        "name": "samsum_private_dialogsum_public",
        "private_corpus": "samsum_train",
        "public_corpus": "dialogsum_train",
        "eval_corpus": "samsum_dev",
        "use_format": False,
    },
}


def json_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl_prefix(path: Path, count: int | None = None) -> list[dict]:
    """Read JSONL rows, optionally stopping after `count` nonempty records.

    SAMSum development loading uses a prefix so later test indices are never
    materialized.
    """
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if count is not None and len(rows) >= count:
                break
    return rows


def assign_ids(rows: list[dict], prefix: str) -> list[dict]:
    assigned = []
    for index, row in enumerate(rows):
        dialogue = row.get("dialogue")
        summary = row.get("summary")
        if not isinstance(dialogue, str) or not isinstance(summary, str):
            raise ValueError(f"{prefix} row {index}: expected dialogue and summary.")
        dialogue, summary = dialogue.strip(), summary.strip()
        if not dialogue or not summary:
            continue
        record_id = row.get("id") or row.get("fname") or f"{prefix}_{index}"
        assigned.append({
            "id": str(record_id),
            "dialogue": dialogue,
            "summary": summary,
            "source_index": index,
        })
    if not assigned:
        raise ValueError(f"No usable rows for {prefix}.")
    ids = [row["id"] for row in assigned]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{prefix}: record IDs must be unique.")
    return assigned


def drop_duplicate_dialogues(rows: list[dict]) -> list[dict]:
    seen = set()
    kept = []
    for row in rows:
        key = dialogue_key(row["dialogue"])
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def filter_against_eval(rows: list[dict], eval_rows: list[dict]) -> list[dict]:
    forbidden = {dialogue_key(row["dialogue"]) for row in eval_rows}
    return [row for row in rows if dialogue_key(row["dialogue"]) not in forbidden]


def load_samsum_train(path: Path) -> list[dict]:
    return drop_duplicate_dialogues(assign_ids(read_jsonl_prefix(path), "samsum_train"))


def load_samsum_dev(path: Path, queries: int) -> list[dict]:
    if queries < 1 or queries > DEV_QUERY_LIMIT:
        raise ValueError(
            f"SAMSum development is limited to indices 0..{DEV_QUERY_LIMIT - 1}."
        )
    rows = assign_ids(read_jsonl_prefix(path, queries), "samsum_dev")
    if len(rows) < queries:
        raise ValueError("SAMSum development prefix is shorter than --queries.")
    # Re-index by original file position so IDs stay samsum_dev_0 .. samsum_dev_{n-1}.
    result = []
    for index, row in enumerate(rows[:queries]):
        result.append({
            **row,
            "id": f"samsum_dev_{index}",
            "source_index": index,
        })
    return result


def load_dialogsum_split(split: str) -> list[dict]:
    if split not in {"train", "validation"}:
        raise ValueError("Round 22 may load only DialogSum train or validation.")
    from datasets import load_dataset

    raw = list(load_dataset("knkarthick/dialogsum", split=split))
    prefix = "dialogsum_train" if split == "train" else "dialogsum_dev"
    return drop_duplicate_dialogues(assign_ids(raw, prefix))


def load_dialogsum_dev(queries: int) -> list[dict]:
    if queries < 1 or queries > DEV_QUERY_LIMIT:
        raise ValueError(
            f"DialogSum development is limited to the first {DEV_QUERY_LIMIT} validation rows."
        )
    rows = load_dialogsum_split("validation")
    if len(rows) < queries:
        raise ValueError("DialogSum validation is shorter than --queries.")
    return rows[:queries]


def records_by_id(rows: list[dict]) -> dict[str, dict]:
    mapping = {row["id"]: row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicate record IDs.")
    return mapping


def permute_rows(rows: list[dict], seed_words) -> list[dict]:
    order = np.random.default_rng(seed_words).permutation(len(rows))
    return [rows[int(index)] for index in order]


def groups_from_rows(rows: list[dict], teachers: int, shard_size: int, seed: int, fingerprint: str):
    required = teachers * shard_size
    if len(rows) < required:
        raise ValueError(f"Need {required} shard records, found {len(rows)}.")
    groups = tuple(
        tuple(row["id"] for row in rows[start:start + shard_size])
        for start in range(0, required, shard_size)
    )
    manifest = FixedTeacherGroups(
        seed=seed,
        group_size=shard_size,
        dataset_fingerprint=fingerprint,
        groups=groups,
    )
    manifest.validate(fingerprint)
    return manifest


def take_public_pool(rows: list[dict], used_ids: set[str], shots: int) -> list[dict]:
    pool = []
    for row in rows:
        if row["id"] in used_ids:
            continue
        pool.append(row)
        if len(pool) == shots:
            return pool
    raise ValueError("Not enough unused public records for the shared prompt pool.")


def build_setting_corpora(setting: str, corpora: dict, queries_eval: list[dict], args):
    spec = SETTING_SPEC[setting]
    private_rows = filter_against_eval(corpora[spec["private_corpus"]], queries_eval)
    public_rows = filter_against_eval(corpora[spec["public_corpus"]], queries_eval)
    setting_index = SETTINGS.index(setting)
    teachers, shard_size, shots = args.teachers, args.shard_size, args.shots
    needed = teachers * shard_size

    if spec["private_corpus"] == spec["public_corpus"]:
        fingerprint = canonical_fingerprint(private_rows)
        ordered = permute_rows(private_rows, [args.seed, setting_index, 11])
        if len(ordered) < 2 * needed + shots:
            raise ValueError(f"Setting {setting}: corpus too small after leakage filtering.")
        private_selected = ordered[:needed]
        public_selected = ordered[needed:2 * needed]
        remainder = ordered[2 * needed:]
        private_groups = groups_from_rows(
            private_selected, teachers, shard_size, args.seed, fingerprint
        )
        public_groups = groups_from_rows(
            public_selected, teachers, shard_size, args.seed, fingerprint
        )
        used = {item for group in private_groups.groups + public_groups.groups for item in group}
        pool = take_public_pool(remainder, used, shots)
        private_records = records_by_id(private_rows)
        public_records = private_records
    else:
        private_fingerprint = canonical_fingerprint(private_rows)
        public_fingerprint = canonical_fingerprint(public_rows)
        private_ordered = permute_rows(private_rows, [args.seed, setting_index, 11])
        public_ordered = permute_rows(public_rows, [args.seed, setting_index, 22])
        if len(private_ordered) < needed or len(public_ordered) < needed + shots:
            raise ValueError(f"Setting {setting}: corpus too small after leakage filtering.")
        private_groups = groups_from_rows(
            private_ordered[:needed], teachers, shard_size, args.seed, private_fingerprint
        )
        public_groups = groups_from_rows(
            public_ordered[:needed], teachers, shard_size, args.seed, public_fingerprint
        )
        used_public = {item for group in public_groups.groups for item in group}
        pool = take_public_pool(public_ordered[needed:], used_public, shots)
        private_records = records_by_id(private_rows)
        public_records = records_by_id(public_rows)

    private_shards = {f"private_{index}": list(group) for index, group in enumerate(private_groups.groups)}
    public_shards = {f"public_{index}": list(group) for index, group in enumerate(public_groups.groups)}
    forbidden = [row["dialogue"] for row in queries_eval]
    if spec["private_corpus"] == spec["public_corpus"]:
        check_shards({**private_shards, **public_shards}, private_records, forbidden, size=shard_size)
    else:
        check_shards(private_shards, private_records, forbidden, size=shard_size)
        check_shards(public_shards, public_records, forbidden, size=shard_size)
    pool_ids = [row["id"] for row in pool]
    shard_ids = {
        item
        for group in private_groups.groups + public_groups.groups
        for item in group
    }
    if set(pool_ids) & shard_ids:
        raise ValueError("Public prompt pool overlaps a teacher shard.")
    for row in pool:
        if dialogue_key(row["dialogue"]) in {dialogue_key(item) for item in forbidden}:
            raise ValueError("Public prompt pool overlaps an evaluation dialogue.")
    return {
        "spec": spec,
        "eval": queries_eval,
        "private_groups": private_groups,
        "public_groups": public_groups,
        "private_records": private_records,
        "public_records": public_records,
        "pool": pool,
        "pool_ids": pool_ids,
    }


def make_prompt(dialogue: str, examples=(), use_format: bool = False) -> str:
    parts = [
        f"Dialogue:\n{row['dialogue']}\nSummary: {row['summary']}"
        for row in examples
    ]
    if use_format:
        instruction = "Summarize the dialogue. Return only the summary. " + FORMAT_RULE
    else:
        instruction = "Summarize the above dialogue. Return only the summary."
    parts.append(f"Dialogue:\n{dialogue}\n\n{instruction}")
    prompt = "\n\n".join(parts)
    return prompt


def prompt_contains_reference(prompt: str, reference: str) -> bool:
    if not reference.strip():
        return False
    return dialogue_key(reference) in dialogue_key(prompt)


def retrieval_seed(seed: int, setting: str, query_index: int, side: str, teacher: int) -> int:
    material = f"{seed}:{setting}:{query_index}:{side}:{teacher}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "little")


def encode_texts(encoder, texts: list[str]) -> np.ndarray:
    if not texts:
        raise ValueError("Cannot encode an empty text list.")
    values = encoder.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=64,
    ).astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Encoder returned a non-finite value.")
    values[[not str(text).strip() for text in texts]] = 0
    return values


def load_encoder(name: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


def shard_embedding_path(output: Path, setting: str, side: str) -> Path:
    return output / "embedding_cache" / f"shards_{setting}_{side}.npz"


def ensure_shard_embeddings(output: Path, setting: str, side: str, groups, records, encoder, encoder_name: str):
    path = shard_embedding_path(output, setting, side)
    ids = [item for group in groups.groups for item in group]
    dialogues = [records[item]["dialogue"] for item in ids]
    fingerprint = json_digest([ids, dialogues, encoder_name])
    if path.is_file():
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["fingerprint"].item()) != fingerprint:
                raise ValueError(f"{path}: shard embedding fingerprint mismatch.")
            vectors = cached["vectors"].astype(np.float64)
            cached_ids = [str(item) for item in cached["ids"].tolist()]
        if cached_ids != ids or vectors.shape[0] != len(ids):
            raise ValueError(f"{path}: shard embedding alignment mismatch.")
        return {key: vectors[index] for index, key in enumerate(ids)}
    vectors = encode_texts(encoder, dialogues)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        fingerprint=np.asarray(fingerprint),
        ids=np.asarray(ids),
        vectors=vectors.astype(np.float32),
    )
    return {key: vectors[index] for index, key in enumerate(ids)}


def build_shard_indexes(groups, records, vectors) -> list[ShardIndex]:
    indexes = []
    for group in groups.groups:
        ids = list(group)
        indexes.append(ShardIndex(
            ids,
            [records[item]["dialogue"] for item in ids],
            np.stack([vectors[item] for item in ids]),
        ))
    return indexes


def retrieve_query(setting_data, query, query_vector, args, setting: str, query_index: int) -> dict:
    payload = {
        "setting": setting,
        "query_index": query_index,
        "query_id": query["id"],
        "retrieval_uses_reference": False,
        "retrieval_uses_summary": False,
        "public_fewshot_ids": list(setting_data["pool_ids"]),
        "private": {},
        "public": {},
    }
    for side, groups, indexes in (
        ("private", setting_data["private_groups"], setting_data["private_indexes"]),
        ("public", setting_data["public_groups"], setting_data["public_indexes"]),
    ):
        side_payload = {}
        for teacher, (group, index) in enumerate(zip(groups.groups, indexes)):
            retrieved = index.retrieve(
                query["dialogue"],
                query_vector,
                retrieval_seed(args.seed, setting, query_index, side, teacher),
                shots=args.shots,
            )
            teacher_payload = {}
            for method in METHODS:
                ids = retrieved[method]["ids"]
                check_selection(ids, group, shots=args.shots)
                teacher_payload[method] = {
                    "ids": ids,
                    "cosines": retrieved[method]["cosines"],
                }
            side_payload[str(teacher)] = teacher_payload
        payload[side] = side_payload
    return payload


def retrieval_cache_path(output: Path, setting: str, query_index: int) -> Path:
    return output / "retrieval_cache" / setting / f"{query_index:04d}.json"


def text_cache_path(output: Path, setting: str, query_index: int) -> Path:
    return output / "text_cache" / setting / f"{query_index:04d}.json"


def embedding_cache_path(output: Path, setting: str, query_index: int) -> Path:
    return output / "embedding_cache" / setting / f"{query_index:04d}.npz"


def bertscore_cache_path(output: Path, setting: str, query_index: int) -> Path:
    return output / "bertscore_cache" / setting / f"{query_index:04d}.npz"


def examples_from_ids(ids, records) -> list[dict]:
    return [records[item] for item in ids]


def generate_query_texts(args, generator, setting_data, query, retrieval, setting: str, query_index: int) -> dict:
    use_format = setting_data["spec"]["use_format"]
    dialogue = query["dialogue"]
    reference = query["summary"]
    zero_prompt = generator.render(make_prompt(dialogue, use_format=use_format))
    public_prompt = generator.render(
        make_prompt(dialogue, setting_data["pool"], use_format=use_format)
    )
    if prompt_contains_reference(zero_prompt, reference) or prompt_contains_reference(public_prompt, reference):
        raise ValueError("Generation prompt leaked the reference summary.")

    teacher_jobs = []
    unique_prompts = []
    prompt_index = {}
    for side in SIDES:
        records = setting_data[f"{side}_records"]
        groups = setting_data[f"{side}_groups"]
        for method in METHODS:
            for teacher in range(args.teachers):
                ids = retrieval[side][str(teacher)][method]["ids"]
                check_selection(ids, groups.groups[teacher], shots=args.shots)
                prompt = generator.render(
                    make_prompt(
                        dialogue,
                        examples_from_ids(ids, records),
                        use_format=use_format,
                    )
                )
                if prompt_contains_reference(prompt, reference):
                    raise ValueError("Teacher prompt leaked the reference summary.")
                if prompt not in prompt_index:
                    prompt_index[prompt] = len(unique_prompts)
                    unique_prompts.append(prompt)
                teacher_jobs.append((side, method, teacher, prompt))

    greedy_prompts = [zero_prompt, public_prompt] + unique_prompts
    greedy_outputs = generator.generate(greedy_prompts, sample=False)
    if len(greedy_outputs) != len(greedy_prompts):
        raise ValueError("Greedy generation returned the wrong number of texts.")
    zero_text = greedy_outputs[0]
    public_greedy = greedy_outputs[1]
    unique_texts = {
        prompt: greedy_outputs[index + 2]
        for index, prompt in enumerate(unique_prompts)
    }

    generator.torch.manual_seed(args.seed + 1000 * SETTINGS.index(setting) + query_index)
    sampled = generator.generate(
        [public_prompt] * (args.candidates - 1),
        sample=True,
    )
    candidates = [public_greedy] + sampled
    if len(candidates) != args.candidates:
        raise ValueError("Candidate pool size mismatch.")

    teachers = {side: {method: [None] * args.teachers for method in METHODS} for side in SIDES}
    for side, method, teacher, prompt in teacher_jobs:
        teachers[side][method][teacher] = unique_texts[prompt]

    return {
        "setting": setting,
        "query_index": query_index,
        "query_id": query["id"],
        "dialogue": dialogue,
        "reference": reference,
        "zero_shot": zero_text,
        "candidates": candidates,
        "public_fewshot_ids": list(setting_data["pool_ids"]),
        "teachers": teachers,
        "generation": {
            "sample_teachers": False,
            "candidate_greedy": 1,
            "candidate_sampled": args.candidates - 1,
            "use_format": use_format,
            "unique_teacher_prompts": len(unique_prompts),
        },
    }


def validate_text_record(record, query, args, setting: str) -> None:
    if record.get("query_id") != query["id"] or record.get("setting") != setting:
        raise ValueError("Text cache query identity mismatch.")
    if record.get("dialogue") != query["dialogue"]:
        raise ValueError("Text cache dialogue mismatch.")
    if len(record.get("candidates", [])) != args.candidates:
        raise ValueError("Text cache candidate count mismatch.")
    teachers = record.get("teachers", {})
    for side in SIDES:
        if side not in teachers:
            raise ValueError("Text cache missing teacher side.")
        for method in METHODS:
            answers = teachers[side].get(method)
            if not isinstance(answers, list) or len(answers) != args.teachers:
                raise ValueError("Text cache teacher answers mismatch.")


def embed_query(encoder, record, encoder_name: str, path: Path) -> dict[str, np.ndarray]:
    texts = [record["zero_shot"]] + record["candidates"]
    layout = [("zero", 1), ("candidates", len(record["candidates"]))]
    for side in SIDES:
        for method in METHODS:
            texts.extend(record["teachers"][side][method])
            layout.append((f"{side}_{method}", len(record["teachers"][side][method])))
    fingerprint = json_digest([texts, encoder_name])
    if path.is_file():
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["fingerprint"].item()) != fingerprint:
                raise ValueError(f"{path}: embedding fingerprint mismatch.")
            return {
                key: cached[key].astype(np.float64)
                for key in cached.files if key != "fingerprint"
            }
    vectors = encode_texts(encoder, texts)
    arrays = {}
    offset = 0
    for name, count in layout:
        arrays[name] = vectors[offset:offset + count].astype(np.float32)
        offset += count
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, fingerprint=np.asarray(fingerprint), **arrays)
    return {key: value.astype(np.float64) for key, value in arrays.items()}


class BertScoreCache:
    def __init__(self, model_path: str, device: str, batch_size: int):
        from bert_score import BERTScorer

        self.scorer = BERTScorer(
            model_type=model_path,
            num_layers=6,
            batch_size=batch_size,
            device=device,
            rescale_with_baseline=False,
        )

    def score_pairs(self, candidates: list[str], references: list[str]) -> np.ndarray:
        _precision, _recall, f1 = self.scorer.score(candidates, references)
        return f1.detach().cpu().numpy().astype(np.float64)


def bertscore_query(scorer: BertScoreCache | None, record, path: Path) -> dict[str, np.ndarray]:
    fingerprint = json_digest([
        record["zero_shot"],
        record["candidates"],
        record["teachers"],
        record["reference"],
    ])
    if path.is_file():
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["fingerprint"].item()) != fingerprint:
                raise ValueError(f"{path}: BERTScore fingerprint mismatch.")
            return {
                key: cached[key].astype(np.float64)
                for key in cached.files if key != "fingerprint"
            }
    if scorer is None:
        raise FileNotFoundError(f"Missing BERTScore cache and no scorer: {path}")

    candidates = record["candidates"]
    arrays = {}
    for side in SIDES:
        for method in METHODS:
            teachers = record["teachers"][side][method]
            refs = [teacher for teacher in teachers for _candidate in candidates]
            cands = candidates * len(teachers)
            arrays[f"{side}_{method}"] = scorer.score_pairs(cands, refs).reshape(
                len(teachers), len(candidates)
            ).astype(np.float32)
    arrays["candidate_reference"] = scorer.score_pairs(
        candidates, [record["reference"]] * len(candidates)
    ).astype(np.float32)
    direct_texts = [record["zero_shot"]]
    for side in SIDES:
        for method in METHODS:
            direct_texts.extend(record["teachers"][side][method])
    arrays["direct_reference"] = scorer.score_pairs(
        direct_texts, [record["reference"]] * len(direct_texts)
    ).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, fingerprint=np.asarray(fingerprint), **arrays)
    return {key: value.astype(np.float64) for key, value in arrays.items()}


def persist_manifests(output: Path, setting: str, setting_data) -> None:
    folder = output / "manifests"
    setting_data["private_groups"].save(folder / f"{setting}_private_groups.json")
    setting_data["public_groups"].save(folder / f"{setting}_public_groups.json")
    write_json(folder / f"{setting}_public_pool.json", {
        "setting": setting,
        "ids": setting_data["pool_ids"],
        "shots": len(setting_data["pool_ids"]),
        "disjoint_from_teacher_shards": True,
    })
    worlds = fixed_worlds()
    write_json(folder / "replacement_worlds.json", {
        "teachers": 8,
        "ratios": {ratio: masks for ratio, masks in worlds.items()},
        "world_counts": {ratio: len(masks) for ratio, masks in worlds.items()},
        "source": "retrieval_methods.fixed_worlds",
    })
    write_json(folder / f"{setting}_membership_masks.json", {
        "setting": setting,
        "protected_unit": "persistent teacher shard",
        "private_group_ids": [list(group) for group in setting_data["private_groups"].groups],
        "public_group_ids": [list(group) for group in setting_data["public_groups"].groups],
        "replacement_worlds": worlds,
        "private_fingerprint": setting_data["private_groups"].dataset_fingerprint,
        "public_fingerprint": setting_data["public_groups"].dataset_fingerprint,
    })


def gpu_snapshot():
    try:
        import torch
    except ImportError:
        return {"cuda_available": False}
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(0),
        "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "memory_allocated_bytes": int(torch.cuda.memory_allocated()),
    }


def parse_settings(value: str) -> tuple[str, ...]:
    settings = tuple(item.strip().upper() for item in value.split(",") if item.strip())
    if not settings or any(item not in SETTINGS for item in settings):
        raise ValueError("Settings must be a comma-separated subset of A,B,C.")
    return settings


def build_config(args) -> dict:
    return {
        "round": 22,
        "model": args.model,
        "encoder": args.encoder,
        "encoder_device": args.encoder_device,
        "bertscore_device": args.bertscore_device,
        "bertscore_layers": 6,
        "bertscore_batch": args.bertscore_batch,
        "samsum_train": str(Path(args.samsum_train).resolve()),
        "samsum_dev": str(Path(args.samsum_dev).resolve()),
        "dialogsum_dataset": "knkarthick/dialogsum",
        "dialogsum_splits_opened": ["train", "validation"],
        "dialogsum_test_opened": False,
        "samsum_dev_indices": [0, args.queries - 1],
        "queries": args.queries,
        "teachers": args.teachers,
        "shard_size": args.shard_size,
        "shots": args.shots,
        "candidates": args.candidates,
        "seed": args.seed,
        "bootstrap": args.bootstrap,
        "settings": list(args.settings),
        "retrieval_methods": list(METHODS),
        "aggregations": list(AGGREGATIONS),
        "primary_comparison": {
            "retrieval": PRIMARY_RETRIEVAL,
            "aggregation": PRIMARY_AGGREGATION,
            "left": f"private_{PRIMARY_RETRIEVAL}_{PRIMARY_AGGREGATION}",
            "right": f"public_{PRIMARY_RETRIEVAL}_{PRIMARY_AGGREGATION}",
        },
        "generation_deterministic_teachers": True,
        "candidate_pool": "1 greedy + 99 sampled public few-shot" if args.candidates == 100
        else f"1 greedy + {args.candidates - 1} sampled public few-shot",
        "smoke": bool(args.smoke),
        "smoke_keeps_full_candidate_pool": True,
        "pac_dp": False,
        "final_test_used": False,
        "batch": args.batch,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "fixed_shards_across_queries": True,
        "retrieval_within_shard_only": True,
        "reference_used_in_retrieval": False,
    }


def prepare_corpora(args) -> dict:
    samsum_dev = load_samsum_dev(args.samsum_dev, args.queries)
    dialogsum_dev = None
    if "B" in args.settings:
        dialogsum_dev = load_dialogsum_dev(args.queries)
    corpora = {
        "samsum_train": load_samsum_train(args.samsum_train),
        "samsum_dev": samsum_dev,
    }
    if any(SETTING_SPEC[setting]["private_corpus"] == "dialogsum_train"
           or SETTING_SPEC[setting]["public_corpus"] == "dialogsum_train"
           for setting in args.settings):
        corpora["dialogsum_train"] = load_dialogsum_split("train")
    if dialogsum_dev is not None:
        corpora["dialogsum_dev"] = dialogsum_dev
    return corpora


def run_generation(args) -> dict:
    started = time.perf_counter()
    gpu_times = {"generation_seconds": 0.0, "embedding_seconds": 0.0, "bertscore_seconds": 0.0}
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch = None

    corpora = prepare_corpora(args)
    encoder = None
    bert = None
    peak_memory = 0
    setting_jobs = []

    for setting in args.settings:
        spec = SETTING_SPEC[setting]
        eval_rows = corpora[spec["eval_corpus"]]
        setting_data = build_setting_corpora(setting, corpora, eval_rows, args)
        persist_manifests(args.output, setting, setting_data)

        if encoder is None:
            encoder = load_encoder(args.encoder, args.encoder_device)
        embed_started = time.perf_counter()
        private_vectors = ensure_shard_embeddings(
            args.output, setting, "private", setting_data["private_groups"],
            setting_data["private_records"], encoder, args.encoder,
        )
        public_vectors = ensure_shard_embeddings(
            args.output, setting, "public", setting_data["public_groups"],
            setting_data["public_records"], encoder, args.encoder,
        )
        query_vectors = encode_texts(encoder, [row["dialogue"] for row in eval_rows])
        gpu_times["embedding_seconds"] += time.perf_counter() - embed_started
        setting_data["private_indexes"] = build_shard_indexes(
            setting_data["private_groups"], setting_data["private_records"], private_vectors
        )
        setting_data["public_indexes"] = build_shard_indexes(
            setting_data["public_groups"], setting_data["public_records"], public_vectors
        )

        missing_text = []
        for query_index, query in enumerate(eval_rows):
            retrieval_path = retrieval_cache_path(args.output, setting, query_index)
            retrieval = retrieve_query(
                setting_data, query, query_vectors[query_index], args, setting, query_index
            )
            if retrieval_path.is_file():
                cached = read_json(retrieval_path)
                if cached != retrieval:
                    raise ValueError(f"{retrieval_path}: retrieval cache mismatch.")
            else:
                write_json(retrieval_path, retrieval)
            text_path = text_cache_path(args.output, setting, query_index)
            if text_path.is_file():
                validate_text_record(read_json(text_path), query, args, setting)
            else:
                missing_text.append((query_index, query, retrieval, text_path))

        setting_jobs.append({
            "setting": setting,
            "eval_rows": eval_rows,
            "setting_data": setting_data,
            "missing_text": missing_text,
        })

    if any(job["missing_text"] for job in setting_jobs):
        gen_args = SimpleNamespace(
            model=args.model,
            batch=args.batch,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
        )
        generator = Generator(gen_args)
        gen_started = time.perf_counter()
        for job in setting_jobs:
            setting = job["setting"]
            eval_rows = job["eval_rows"]
            for query_index, query, retrieval, text_path in job["missing_text"]:
                record = generate_query_texts(
                    args, generator, job["setting_data"], query, retrieval, setting, query_index
                )
                write_json(text_path, record)
                print(
                    f"Generated {setting} {query_index + 1}/{len(eval_rows)}: {query['id']}",
                    flush=True,
                )
        gpu_times["generation_seconds"] += time.perf_counter() - gen_started
        if torch is not None and torch.cuda.is_available():
            peak_memory = max(peak_memory, int(torch.cuda.max_memory_allocated()))
        del generator
        generator = None
        if torch is not None:
            torch.cuda.empty_cache()

    if encoder is None:
        encoder = load_encoder(args.encoder, args.encoder_device)

    for job in setting_jobs:
        setting = job["setting"]
        eval_rows = job["eval_rows"]
        embed_started = time.perf_counter()
        for query_index, query in enumerate(eval_rows):
            record = read_json(text_cache_path(args.output, setting, query_index))
            validate_text_record(record, query, args, setting)
            embed_query(
                encoder, record, args.encoder,
                embedding_cache_path(args.output, setting, query_index),
            )
        gpu_times["embedding_seconds"] += time.perf_counter() - embed_started

        missing_bert = [
            query_index for query_index in range(len(eval_rows))
            if not bertscore_cache_path(args.output, setting, query_index).is_file()
        ]
        if missing_bert and bert is None:
            bert = BertScoreCache(args.encoder, args.bertscore_device, args.bertscore_batch)
        bert_started = time.perf_counter()
        for query_index in range(len(eval_rows)):
            record = read_json(text_cache_path(args.output, setting, query_index))
            bertscore_query(
                bert, record, bertscore_cache_path(args.output, setting, query_index)
            )
        gpu_times["bertscore_seconds"] += time.perf_counter() - bert_started
        print(f"Cached setting {setting} ({len(eval_rows)} queries).", flush=True)

    snapshot = gpu_snapshot()
    if snapshot.get("cuda_available"):
        peak_memory = max(peak_memory, snapshot.get("max_memory_allocated_bytes", 0))
    cost = {
        "wall_seconds": time.perf_counter() - started,
        **gpu_times,
        "peak_gpu_memory_bytes": peak_memory,
        "gpu": snapshot,
        "queries": args.queries,
        "settings": list(args.settings),
        "smoke": bool(args.smoke),
        "candidates": args.candidates,
    }
    write_json(args.output / "compute_cost.json", cost)
    return cost


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--encoder-device", default="cpu")
    parser.add_argument("--bertscore-device", default="cuda")
    parser.add_argument("--bertscore-batch", type=int, default=128)
    parser.add_argument("--samsum-train", type=Path, default=DEFAULT_SAMSUM_TRAIN)
    parser.add_argument("--samsum-dev", type=Path, default=DEFAULT_SAMSUM_DEV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--teachers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--shots", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--settings", default="A,B,C")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args(argv)
    args.settings = parse_settings(args.settings)
    if args.smoke:
        args.queries = 2
    if min(args.queries, args.teachers, args.shard_size, args.shots, args.candidates) < 1:
        parser.error("queries, teachers, shard size, shots, and candidates must be positive.")
    if args.shots > args.shard_size:
        parser.error("shots cannot exceed shard size.")
    if args.teachers != 8:
        parser.error("Round 22 replacement worlds require exactly 8 teachers.")
    if args.queries > DEV_QUERY_LIMIT:
        parser.error(f"Development evaluation is limited to {DEV_QUERY_LIMIT} queries.")
    if min(args.batch, args.bootstrap, args.bertscore_batch, args.max_input_tokens, args.max_new_tokens) < 1:
        parser.error("Batch, bootstrap, and token limits must be positive.")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    config = build_config(args)
    config_path = args.output / "config.json"
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError("Round 22 output directory contains a different configuration.")
    write_json(config_path, config)

    if not args.analyze_only:
        run_generation(args)

    try:
        from .analyze_round22_retrieval import run_analysis
    except ImportError:
        from analyze_round22_retrieval import run_analysis

    summary = run_analysis(args.output, bootstrap=args.bootstrap, seed=args.seed)
    print(summary.get("table", ""), flush=True)
    return summary


if __name__ == "__main__":
    main()
