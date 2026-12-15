"""BANKING77 loading, stratified development splits, and fingerprints.

The official test split is never opened for Round 23 tuning or evaluation.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DATASET_NAME = "PolyAI/banking77"
ALLOWED_SPLITS = ("train",)
FORBIDDEN_SPLITS = ("test",)


def text_key(text: str) -> str:
    return " ".join(str(text).casefold().split())


def canonical_fingerprint(rows: Sequence[Mapping[str, object]]) -> str:
    payload = json.dumps(
        list(rows), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assert_split_allowed(split: str) -> None:
    if split in FORBIDDEN_SPLITS or split != "train":
        raise ValueError(
            "Round 23 may load only the BANKING77 train split. "
            "The official test split stays closed."
        )


def load_banking77_split(split: str):
    """Load one BANKING77 split. Test is rejected before any download call."""
    assert_split_allowed(split)
    from datasets import load_dataset

    return load_dataset(DATASET_NAME, split=split)


def load_banking77_train_only() -> tuple[list[dict], list[str], dict]:
    """Load training rows only. Never materialize the official test split."""
    raw = load_banking77_split("train")
    names = list(raw.features["label"].names)
    rows = []
    seen = set()
    duplicates = 0
    empty = 0
    for index, item in enumerate(raw):
        text = str(item["text"]).strip()
        label = int(item["label"])
        key = text_key(text)
        if not text:
            empty += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        rows.append({
            "id": f"train_{index}",
            "text": text,
            "label": label,
            "label_name": names[label],
            "source_index": index,
        })
    if not rows:
        raise ValueError("No usable BANKING77 training rows.")
    stats = {
        "raw_train_rows": int(len(raw)),
        "kept_rows": len(rows),
        "duplicate_texts_removed": duplicates,
        "empty_texts_removed": empty,
        "n_label_names": len(names),
        "test_split_opened": False,
        "splits_opened": ["train"],
    }
    return rows, names, stats


def sample_classes(label_names: Sequence[str], n_classes: int, seed: int) -> list[int]:
    """Fixed random class sample. Never chosen by model performance."""
    if n_classes < 1 or n_classes > len(label_names):
        raise ValueError("Invalid n_classes.")
    order = np.random.default_rng(seed).choice(len(label_names), n_classes, replace=False)
    return sorted(int(x) for x in order)


def filter_classes(rows: Sequence[dict], class_ids: Sequence[int]) -> list[dict]:
    allowed = set(int(item) for item in class_ids)
    remap = {old: new for new, old in enumerate(class_ids)}
    out = []
    for row in rows:
        if int(row["label"]) not in allowed:
            continue
        out.append({
            **row,
            "global_label": int(row["label"]),
            "label": remap[int(row["label"])],
            "label_name": row["label_name"],
        })
    return out


def _round_robin_take(buckets: dict[int, list[dict]], labels: Sequence[int], n: int) -> list[dict]:
    selected: list[dict] = []
    while len(selected) < n:
        progressed = False
        for label in labels:
            if buckets[label] and len(selected) < n:
                selected.append(buckets[label].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


def stratified_split(
    rows: Sequence[dict],
    n_queries: int,
    seed: int,
    public_fraction: float = 0.5,
) -> dict[str, list[dict]]:
    """Split filtered train into development queries, public pool, private pool."""
    by_label: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[int(row["label"])].append(row)
    labels = sorted(by_label)
    if not labels:
        raise ValueError("Empty class-filtered corpus.")
    if n_queries < 1:
        raise ValueError("Need at least one development query.")
    # Full pilots stay class-balanced. Smoke may request fewer queries than classes.
    rng = np.random.default_rng(seed)
    query_buckets: dict[int, list[dict]] = {}
    remainder: list[dict] = []
    for label in labels:
        pool = list(by_label[label])
        rng.shuffle(pool)
        # Keep enough leftover rows for public/private shards.
        reserve = min(len(pool) - 1, max(8, len(pool) // 5))
        take = min(len(pool) - reserve, max(1, n_queries // len(labels) + 2))
        if take < 1:
            raise ValueError(f"Label {label} lacks enough rows for queries and demos.")
        query_buckets[label] = pool[:take]
        remainder.extend(pool[take:])
    queries = _round_robin_take(query_buckets, labels, n_queries)
    if len(queries) < n_queries:
        raise ValueError("Unable to draw the requested stratified query count.")
    query_ids = {row["id"] for row in queries}
    query_keys = {text_key(row["text"]) for row in queries}
    remainder = [
        row for row in remainder
        if row["id"] not in query_ids and text_key(row["text"]) not in query_keys
    ]
    public, private = [], []
    by_rem: dict[int, list[dict]] = defaultdict(list)
    for row in remainder:
        by_rem[int(row["label"])].append(row)
    for label in labels:
        pool = list(by_rem[label])
        rng.shuffle(pool)
        if len(pool) < 2:
            raise ValueError(f"Label {label} lacks leftover rows for public/private pools.")
        cut = int(round(len(pool) * public_fraction))
        cut = min(max(cut, 1), len(pool) - 1)
        public.extend(pool[:cut])
        private.extend(pool[cut:])
    if not public or not private:
        raise ValueError("Public or private pool is empty after stratified split.")
    check_split_disjoint(queries, public, private)
    return {
        "queries": queries,
        "public_pool": public,
        "private_pool": private,
    }


def check_split_disjoint(
    queries: Sequence[dict],
    public_pool: Sequence[dict],
    private_pool: Sequence[dict],
) -> dict:
    groups = {
        "queries": queries,
        "public_pool": public_pool,
        "private_pool": private_pool,
    }
    ids = {name: [row["id"] for row in rows] for name, rows in groups.items()}
    texts = {name: [text_key(row["text"]) for row in rows] for name, rows in groups.items()}
    findings = {"id_overlap": {}, "text_overlap": {}, "duplicate_ids": {}, "duplicate_texts": {}}
    for name, values in ids.items():
        findings["duplicate_ids"][name] = len(values) - len(set(values))
        findings["duplicate_texts"][name] = len(texts[name]) - len(set(texts[name]))
        if findings["duplicate_ids"][name] or findings["duplicate_texts"][name]:
            raise ValueError(f"{name} contains duplicate IDs or texts.")
    names = list(groups)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            id_overlap = sorted(set(ids[left]) & set(ids[right]))
            text_overlap = sorted(set(texts[left]) & set(texts[right]))
            findings["id_overlap"][f"{left}__{right}"] = id_overlap[:5]
            findings["text_overlap"][f"{left}__{right}"] = text_overlap[:5]
            if id_overlap or text_overlap:
                raise ValueError(f"Leakage between {left} and {right}.")
    findings["ok"] = True
    return findings


def ids_of(rows: Iterable[Mapping[str, object]]) -> list[str]:
    return [str(row["id"]) for row in rows]


def build_dataset_bundle(
    n_classes: int,
    n_queries: int,
    seed: int,
    class_sample_seed: int,
    pilot: bool,
    rows: Sequence[dict] | None = None,
    all_names: Sequence[str] | None = None,
    load_stats: dict | None = None,
) -> dict:
    if rows is None or all_names is None:
        train_rows, loaded_names, stats = load_banking77_train_only()
        all_names = loaded_names
        rows = train_rows
        load_stats = stats
    else:
        load_stats = load_stats or {
            "raw_train_rows": len(rows),
            "kept_rows": len(rows),
            "test_split_opened": False,
            "splits_opened": ["train"],
        }
    if load_stats.get("test_split_opened"):
        raise ValueError("Dataset loader reported that the test split was opened.")
    if pilot:
        class_ids = sample_classes(list(all_names), n_classes, class_sample_seed)
    else:
        class_ids = list(range(len(all_names)))
        if n_classes not in (len(all_names), 0) and n_classes != len(class_ids):
            # Full 77-class hook: ignore a mismatched n_classes when pilot is false.
            class_ids = list(range(len(all_names)))
    filtered = filter_classes(rows, class_ids)
    splits = stratified_split(filtered, n_queries=n_queries, seed=seed)
    selected_names = [all_names[i] for i in class_ids]
    leakage = check_split_disjoint(
        splits["queries"], splits["public_pool"], splits["private_pool"]
    )
    return {
        "pilot": bool(pilot),
        "n_classes": len(class_ids),
        "global_class_ids": class_ids,
        "label_names": selected_names,
        "all_label_names": list(all_names),
        "splits": splits,
        "fingerprint": {
            "train_filtered": canonical_fingerprint(filtered),
            "queries": canonical_fingerprint(splits["queries"]),
            "public_pool": canonical_fingerprint(splits["public_pool"]),
            "private_pool": canonical_fingerprint(splits["private_pool"]),
        },
        "ids": {
            "queries": ids_of(splits["queries"]),
            "public_pool": ids_of(splits["public_pool"]),
            "private_pool": ids_of(splits["private_pool"]),
        },
        "counts": {
            "queries": len(splits["queries"]),
            "public_pool": len(splits["public_pool"]),
            "private_pool": len(splits["private_pool"]),
            "per_class_queries": dict(Counter(int(row["label"]) for row in splits["queries"])),
            "per_class_public": dict(Counter(int(row["label"]) for row in splits["public_pool"])),
            "per_class_private": dict(Counter(int(row["label"]) for row in splits["private_pool"])),
        },
        "load_stats": load_stats,
        "leakage": leakage,
        "test_split_opened": False,
        "class_sample_seed": class_sample_seed,
        "split_seed": seed,
        "class_sample_rule": "numpy Generator.choice without replacement; not performance-based",
    }


def dataset_manifest(bundle: dict) -> dict:
    return {
        "dataset": DATASET_NAME,
        "pilot": bundle["pilot"],
        "n_classes": bundle["n_classes"],
        "global_class_ids": bundle["global_class_ids"],
        "label_names": bundle["label_names"],
        "all_label_names": bundle["all_label_names"],
        "fingerprint": bundle["fingerprint"],
        "ids": bundle["ids"],
        "counts": bundle["counts"],
        "load_stats": bundle["load_stats"],
        "leakage": bundle["leakage"],
        "test_split_opened": False,
        "class_sample_seed": bundle["class_sample_seed"],
        "split_seed": bundle["split_seed"],
        "class_sample_rule": bundle["class_sample_rule"],
        "protected_note": "Private labels are stored only in local caches, not in public tables.",
    }
