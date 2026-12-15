"""Fixed teacher shard protocol for Round 23.

Teacher identity is a persistent demonstration shard reused for every query.
The secret is shard membership, not a claim of record-level privacy.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from .data import canonical_fingerprint, text_key, write_json
except ImportError:
    from data import canonical_fingerprint, text_key, write_json


def _stable_seed(*parts: object) -> int:
    material = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "little")


def build_class_balanced_shards(
    pool: list[dict],
    teacher_count: int,
    demos_per_teacher: int,
    seed: int,
    side: str,
) -> dict:
    """Create disjoint class-balanced shards with fixed IDs."""
    if teacher_count < 1:
        raise ValueError("teacher_count must be positive.")
    by_label: dict[int, list[dict]] = defaultdict(list)
    for row in pool:
        by_label[int(row["label"])].append(row)
    labels = sorted(by_label)
    if not labels:
        raise ValueError(f"{side}: empty demonstration pool.")
    rng = np.random.default_rng(seed)
    for label in labels:
        rng.shuffle(by_label[label])

    shards: list[list[dict]] = [[] for _ in range(teacher_count)]
    for label in labels:
        for index, row in enumerate(by_label[label]):
            shards[index % teacher_count].append(row)

    min_size = min(len(shard) for shard in shards)
    if min_size < demos_per_teacher:
        raise ValueError(
            f"{side}: shard size {min_size} < demos_per_teacher {demos_per_teacher}."
        )
    shard_size = min_size
    final = []
    for shard in shards:
        rng.shuffle(shard)
        chosen = shard[:shard_size]
        final.append(tuple(row["id"] for row in chosen))

    records = {row["id"]: row for shard in shards for row in shard}
    kept_ids = {item for group in final for item in group}
    records = {key: records[key] for key in kept_ids}
    groups = tuple(final)
    flattened = [item for group in groups for item in group]
    if len(flattened) != len(set(flattened)):
        raise ValueError(f"{side}: teacher shards overlap.")
    if any(len(group) != shard_size for group in groups):
        raise ValueError(f"{side}: shards are not equal sized.")
    return {
        "side": side,
        "teacher_count": teacher_count,
        "shard_size": shard_size,
        "demos_per_teacher": demos_per_teacher,
        "seed": seed,
        "groups": [list(group) for group in groups],
        "records": records,
        "fingerprint": canonical_fingerprint([records[i] for i in sorted(records)]),
        "protected_unit": "persistent teacher shard membership",
        "class_balanced": True,
    }


def pair_public_private_shards(
    public_pool: list[dict],
    private_pool: list[dict],
    teacher_count: int,
    demos_per_teacher: int,
    seed: int,
) -> dict:
    public = build_class_balanced_shards(
        public_pool, teacher_count, demos_per_teacher, seed, "public"
    )
    private = build_class_balanced_shards(
        private_pool, teacher_count, demos_per_teacher, seed + 1, "private"
    )
    size = min(public["shard_size"], private["shard_size"])
    if size < demos_per_teacher:
        raise ValueError("Matched shard size is smaller than demos_per_teacher.")
    for side in (public, private):
        trimmed = [list(group)[:size] for group in side["groups"]]
        side["groups"] = trimmed
        side["shard_size"] = size
        kept = {item for group in trimmed for item in group}
        side["records"] = {key: side["records"][key] for key in kept}
        side["fingerprint"] = canonical_fingerprint(
            [side["records"][i] for i in sorted(side["records"])]
        )
    public_ids = {item for group in public["groups"] for item in group}
    private_ids = {item for group in private["groups"] for item in group}
    if public_ids & private_ids:
        raise ValueError("Public and private shards share record IDs.")
    public_texts = {text_key(row["text"]) for row in public["records"].values()}
    private_texts = {text_key(row["text"]) for row in private["records"].values()}
    if public_texts & private_texts:
        raise ValueError("Public and private shards share normalized texts.")
    if len(public["groups"]) != len(private["groups"]):
        raise ValueError("Public/private teacher pairs are not aligned.")
    return {
        "public": public,
        "private": private,
        "shard_size": size,
        "paired": True,
        "secret": "teacher shard membership",
        "record_level_privacy_claimed": False,
    }


def check_query_leakage(queries: Sequence[dict], paired: dict) -> dict:
    query_ids = {row["id"] for row in queries}
    query_texts = {text_key(row["text"]) for row in queries}
    findings = {}
    for side_name in ("public", "private"):
        side = paired[side_name]
        shard_ids = {item for group in side["groups"] for item in group}
        shard_texts = {text_key(side["records"][item]["text"]) for item in shard_ids}
        id_hits = sorted(query_ids & shard_ids)
        text_hits = sorted(query_texts & shard_texts)
        findings[f"{side_name}_id_overlap"] = id_hits[:5]
        findings[f"{side_name}_text_overlap"] = text_hits[:5]
        if id_hits or text_hits:
            raise ValueError(f"Development queries leak into {side_name} shards.")
    findings["ok"] = True
    return findings


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def bm25_rank(query_text: str, rows: Sequence[dict]) -> list[str]:
    """Shard-local BM25 ranking. Query labels are never used."""
    docs = [_tokens(row["text"]) for row in rows]
    n = len(docs)
    if not n:
        raise ValueError("Cannot rank an empty shard.")
    tf = [Counter(doc) for doc in docs]
    lengths = np.array([sum(freq.values()) for freq in tf], dtype=np.float64)
    norm = 1.5 * (0.25 + 0.75 * lengths / max(float(lengths.mean()), 1e-12))
    df = Counter(term for freq in tf for term in freq)
    idf = {term: math.log1p((n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
    query = Counter(_tokens(query_text))
    scores = np.zeros(n, dtype=np.float64)
    for term, occurrences in query.items():
        if term not in idf:
            continue
        freq = np.array([doc[term] for doc in tf], dtype=np.float64)
        scores += occurrences * idf[term] * freq * 2.5 / (freq + norm)
    order = np.argsort(-scores, kind="stable")
    return [rows[int(index)]["id"] for index in order]


def select_demos(
    shard_ids: Sequence[str],
    records: dict,
    demos: int,
    seed: int,
    query_text: str,
    method: str = "balanced_random",
    query_label: int | None = None,
) -> list[str]:
    """Select demonstrations inside one fixed shard. Never uses the query label."""
    if query_label is not None:
        raise ValueError("Demonstration selection must not receive the query label.")
    if demos < 1 or demos > len(shard_ids):
        raise ValueError("Invalid demonstration count for shard.")
    rows = [records[i] for i in shard_ids]
    if method in {"balanced_random", "class_balanced_random"}:
        by_label: dict[int, list[dict]] = defaultdict(list)
        for row in rows:
            by_label[int(row["label"])].append(row)
        rng = np.random.default_rng(seed)
        for label in by_label:
            rng.shuffle(by_label[label])
        selected = []
        labels = sorted(by_label)
        while len(selected) < demos:
            progressed = False
            for label in labels:
                if by_label[label] and len(selected) < demos:
                    selected.append(by_label[label].pop(0)["id"])
                    progressed = True
            if not progressed:
                break
        if len(selected) < demos:
            remaining = [row["id"] for row in rows if row["id"] not in set(selected)]
            rng.shuffle(remaining)
            selected.extend(remaining[: demos - len(selected)])
        chosen = selected[:demos]
    elif method == "bm25":
        chosen = bm25_rank(query_text, rows)[:demos]
    else:
        raise ValueError(f"Unknown demonstration selection method: {method}")
    if len(chosen) != demos or len(set(chosen)) != demos:
        raise ValueError("Demonstration selection did not return unique IDs.")
    if not set(chosen).issubset(set(shard_ids)):
        raise ValueError("Demonstration selection left the teacher shard.")
    return chosen


def take_limited_public(
    public_pool: Sequence[dict],
    per_class: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Reserve a class-balanced limited public set and return the remainder."""
    if per_class < 1:
        raise ValueError("per_class must be positive.")
    by_label: dict[int, list[dict]] = defaultdict(list)
    for row in public_pool:
        by_label[int(row["label"])].append(row)
    rng = np.random.default_rng(seed)
    limited = []
    remainder = []
    for label in sorted(by_label):
        pool = list(by_label[label])
        rng.shuffle(pool)
        if len(pool) <= per_class:
            raise ValueError(f"Class {label} cannot spare {per_class} limited public examples.")
        limited.extend(pool[:per_class])
        remainder.extend(pool[per_class:])
    return limited, remainder


def class_balanced_from_pool(pool: Sequence[dict], demos: int, seed: int) -> list[dict]:
    by_label: dict[int, list[dict]] = defaultdict(list)
    for row in pool:
        by_label[int(row["label"])].append(row)
    rng = np.random.default_rng(seed)
    for label in by_label:
        rng.shuffle(by_label[label])
    selected = []
    labels = sorted(by_label)
    while len(selected) < demos:
        progressed = False
        for label in labels:
            if by_label[label] and len(selected) < demos:
                selected.append(by_label[label].pop(0))
                progressed = True
        if not progressed:
            break
    if len(selected) < demos:
        raise ValueError("Pool is too small for the requested class-balanced sample.")
    return selected[:demos]


def save_shard_manifest(path: Path, payload: dict) -> None:
    serializable = dict(payload)
    for side_name in ("public", "private"):
        if side_name in serializable and isinstance(serializable[side_name], dict):
            side = dict(serializable[side_name])
            side.pop("records", None)
            serializable[side_name] = side
    write_json(path, serializable)


def selection_seed(seed: int, setting: str, query_id: str, side: str, teacher: int) -> int:
    return _stable_seed(seed, setting, query_id, side, teacher)
