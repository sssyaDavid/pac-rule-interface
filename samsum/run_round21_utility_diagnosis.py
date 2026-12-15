"""Round 21: audit noiseless private utility and candidate ranking.

Reproduction command (from the repository root):

    /home/sleep/miniforge3/envs/tianyu/bin/python \
      samsum/run_round21_utility_diagnosis.py \
      --output outputs/samsum/round21

The runner reads the fixed-group SAMSum Round 16 and DialogSum Round 20
development caches.  It never generates Llama text and never opens an unseen
final-test split.
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Callable

import numpy as np
from rouge_score import rouge_scorer

try:
    from .aggregation_methods import (
        AggregationResult,
        borda_count,
        candidate_self_consistency,
        confidence_weighted,
        majority_voting,
        mean_embedding,
        reciprocal_rank_fusion,
        soft_voting,
        utility_mbr,
    )
except ImportError:
    from aggregation_methods import (
        AggregationResult,
        borda_count,
        candidate_self_consistency,
        confidence_weighted,
        majority_voting,
        mean_embedding,
        reciprocal_rank_fusion,
        soft_voting,
        utility_mbr,
    )


METRICS = ("rouge1", "rouge2", "rougeL")
TEMPERATURES = (0.05, 0.1, 0.2, 0.5, 1.0)
POOL_SIZES = (10, 25, 50, 100)
REFERENCE_METHODS = {
    "candidate_oracle",
    "best_individual_teacher_oracle",
}
_ROUGE_CACHE: dict[tuple[str, int], dict[str, np.ndarray]] = {}


@dataclass
class QueryData:
    dataset: str
    query_index: int
    query_id: str
    dialogue: str
    reference: str
    zero_text: str
    private_texts: list[str]
    public_texts: list[str]
    candidate_texts: list[str]
    private_embeddings: np.ndarray
    public_embeddings: np.ndarray
    candidate_embeddings: np.ndarray
    masks: np.ndarray
    anchor_description: str


def json_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def replacement_masks(teachers: int, worlds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, teachers, worlds])
    masks = np.zeros((worlds, teachers), dtype=np.uint8)
    for row in range(0, worlds, 2):
        masks[row, rng.choice(teachers, size=teachers // 2, replace=False)] = 1
        masks[row + 1] = 1 - masks[row]
    if not np.all(masks.sum(axis=0) * 2 == worlds):
        raise AssertionError("Replacement masks must give every slot prior 0.5.")
    return masks


def load_samsum(root: Path) -> tuple[list[QueryData], dict]:
    generated = root / "generated"
    embeddings = root / "embeddings"
    rows = []
    schemas = set()
    masks = replacement_masks(32, 128, 42)
    for query in range(64):
        text_paths = [
            path for path in generated.glob(f"{query:04d}_*.json")
            if "internal" not in path.name
        ]
        if len(text_paths) != 1:
            raise ValueError(f"SAMSum query {query}: expected one design cache, found {text_paths}.")
        record = json.loads(text_paths[0].read_text(encoding="utf-8"))
        vector_path = None
        arrays = None
        for path in embeddings.glob(f"{query:04d}_*.npz"):
            with np.load(path, allow_pickle=False) as cached:
                if cached["private"].shape == (32, 384):
                    if vector_path is not None:
                        raise ValueError(f"SAMSum query {query}: multiple 384-d caches.")
                    vector_path = path
                    arrays = {key: cached[key].astype(np.float64) for key in cached.files}
        if arrays is None:
            raise FileNotFoundError(f"SAMSum query {query}: MiniLM embedding cache missing.")
        candidates = record["candidates"]["public_fewshot"]
        if (
            len(record["private"]) != 32
            or len(record["replacement"]) != 32
            or len(candidates) != 100
            or arrays["public_fewshot"].shape != (100, 384)
        ):
            raise ValueError(f"SAMSum query {query}: cache schema mismatch.")
        schemas.add(
            (
                len(record["private"]),
                len(record["replacement"]),
                len(candidates),
                arrays["private"].shape[-1],
            )
        )
        rows.append(QueryData(
            dataset="samsum_dev",
            query_index=query,
            query_id=f"samsum_dev_{query}",
            dialogue=record["dialogue"],
            reference=record["reference"],
            zero_text=record["direct"],
            private_texts=record["private"],
            public_texts=record["replacement"],
            candidate_texts=candidates,
            private_embeddings=arrays["private"],
            public_embeddings=arrays["replacement"],
            candidate_embeddings=arrays["public_fewshot"],
            masks=masks,
            anchor_description=(
                "candidate 0 is the first sampled public-few-shot candidate; "
                "the cache does not contain zero-shot inside this pool"
            ),
        ))
    inventory = {
        "dataset": "SAMSum development used by Round 16",
        "source": str(root),
        "queries": len(rows),
        "query_indices": [0, 63],
        "split_status": "development (SAMSum test indices 0-63, already used for tuning)",
        "private_teachers": 32,
        "public_replacement_teachers": 32,
        "candidates": 100,
        "embedding_dimension": 384,
        "schemas": [list(value) for value in sorted(schemas)],
        "text_cache_files": len(list(generated.glob("*.json"))),
        "embedding_cache_files": len(list(embeddings.glob("*.npz"))),
        "worlds": 128,
        "world_masks_persisted": False,
        "world_masks_reconstructed_from_seed": 42,
        "fixed_teacher_slots_across_queries": True,
        "references_available": True,
        "group_ids_available": False,
        "candidate_anchor": rows[0].anchor_description,
    }
    return rows, inventory


def _dialogsum_references(manifest: dict) -> dict[str, dict]:
    from datasets import load_dataset

    raw = list(load_dataset("knkarthick/dialogsum", split="validation"))
    mapping = {
        str(row.get("id") or row.get("fname") or f"dev_{index}"): {
            "dialogue": row["dialogue"].strip(),
            "summary": row["summary"].strip(),
        }
        for index, row in enumerate(raw)
    }
    missing = [item for item in manifest["test_or_dev_ids"] if item not in mapping]
    if missing:
        raise ValueError(f"DialogSum manifest references missing validation IDs: {missing[:3]}")
    return mapping


def _encode_dialogsum(
    root: Path,
    manifest: dict,
    output: Path,
    encoder_name: str,
    device: str,
) -> list[QueryData]:
    from sentence_transformers import SentenceTransformer

    references = _dialogsum_references(manifest)
    masks = np.asarray(manifest["world_masks"], dtype=np.uint8)
    cache_dir = output / "embedding_cache" / "dialogsum"
    cache_dir.mkdir(parents=True, exist_ok=True)
    encoder = None
    rows = []
    for query, query_id in enumerate(manifest["test_or_dev_ids"]):
        record = json.loads(
            (root / "text_cache" / f"{query:04d}.json").read_text(encoding="utf-8")
        )
        cache_path = cache_dir / f"{query:04d}.npz"
        material = [
            record["private"], record["replacement"], record["public_fewshot_pool"],
            encoder_name,
        ]
        fingerprint = json_digest(material)
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) != fingerprint:
                    raise ValueError(f"DialogSum query {query}: embedding fingerprint mismatch.")
                private = cached["private"].astype(np.float64)
                public = cached["public"].astype(np.float64)
                candidates = cached["candidates"].astype(np.float64)
        else:
            if encoder is None:
                encoder = SentenceTransformer(encoder_name, device=device)
            texts = record["private"] + record["replacement"] + record["public_fewshot_pool"]
            values = encoder.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=64,
            ).astype(np.float32)
            private = values[:32]
            public = values[32:64]
            candidates = values[64:]
            np.savez_compressed(
                cache_path,
                fingerprint=np.asarray(fingerprint),
                private=private,
                public=public,
                candidates=candidates,
            )
        if private.shape != (32, 384) or public.shape != (32, 384) or candidates.shape != (100, 384):
            raise ValueError(f"DialogSum query {query}: unexpected embedding shape.")
        rows.append(QueryData(
            dataset="dialogsum_dev",
            query_index=query,
            query_id=query_id,
            dialogue=references[query_id]["dialogue"],
            reference=references[query_id]["summary"],
            zero_text=record["zero"],
            private_texts=record["private"],
            public_texts=record["replacement"],
            candidate_texts=record["public_fewshot_pool"],
            private_embeddings=private,
            public_embeddings=public,
            candidate_embeddings=candidates,
            masks=masks,
            anchor_description="candidate 0 is the greedy public-few-shot candidate",
        ))
    return rows


def load_dialogsum(
    root: Path,
    output: Path,
    encoder_name: str,
    device: str,
) -> tuple[list[QueryData], dict]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = _encode_dialogsum(root, manifest, output, encoder_name, device)
    inventory = {
        "dataset": "DialogSum validation used by Round 20",
        "source": str(root),
        "queries": len(rows),
        "split_status": "development (validation); final test remains unopened",
        "private_teachers": 32,
        "public_replacement_teachers": 32,
        "candidates": 100,
        "embedding_dimension": 384,
        "text_cache_files": len(list((root / "text_cache").glob("*.json"))),
        "worlds": int(rows[0].masks.shape[0]),
        "world_masks_persisted": True,
        "world_masks_source": "manifest.json",
        "private_slots_per_world_min": int(rows[0].masks.sum(axis=1).min()),
        "private_slots_per_world_max": int(rows[0].masks.sum(axis=1).max()),
        "exactly_half_private_worlds": int(np.count_nonzero(
            rows[0].masks.sum(axis=1) * 2 == rows[0].masks.shape[1]
        )),
        "fixed_teacher_groups_across_queries": True,
        "references_available": True,
        "group_ids_available": True,
        "manifest_fingerprint": manifest["selected_data_sha256"],
        "candidate_anchor": rows[0].anchor_description,
    }
    return rows, inventory


def supplementary_cache_inventory() -> list[dict]:
    consolidated = Path(
        "/home/sleep/tianyu/DP-ICL/outputs/esa_replacement/replacement_eval.npz"
    )
    with np.load(consolidated, allow_pickle=False) as cached:
        consolidated_shapes = {
            key: list(cached[key].shape) for key in cached.files
        }
    return [
        {
            "dataset": "SAMSum Round 17 consolidated development cache",
            "source": str(consolidated),
            "used_by_round21": False,
            "reason": (
                "The Round 16 per-query text and MiniLM caches contain the same "
                "64-query material and are required for text-based aggregation."
            ),
            "arrays": consolidated_shapes,
            "sha256": hashlib.sha256(consolidated.read_bytes()).hexdigest(),
            "world_masks_persisted": "masks" in consolidated_shapes,
            "provenance_limitation": (
                "The NPZ has no query/group IDs, model or encoder identity, "
                "source-data hash, references, or generation configuration."
            ),
        },
        {
            "dataset": "SAMSum Round 18/19 sampled test artifacts",
            "sources": [
                "/home/sleep/tianyu/DP-ICL/outputs/samsum_table4_llama31_8b",
                "/home/sleep/tianyu/DP-ICL/outputs/samsum_ksa_table4_llama31_8b",
            ],
            "used_by_round21": False,
            "reason": (
                "Final-test artifacts already used in Rounds 18/19; teacher "
                "groups are query-specific and persistent group IDs are absent."
            ),
            "queries": 100,
        },
        {
            "dataset": "SAMSum anchored holdout artifact",
            "source": (
                "/home/sleep/tianyu/DP-ICL/outputs/"
                "esa_llama8b/anchored_holdout64"
            ),
            "used_by_round21": False,
            "reason": "Frozen holdout/final-test artifact; excluded from development.",
        },
        {
            "dataset": "Incomplete calibration and opaque generation caches",
            "sources": [
                "/home/sleep/tianyu/DP-ICL/outputs/esa_replacement/public_calibration_parts/0000.partial.npz",
                "/home/sleep/tianyu/DP-ICL/outputs/esa_replacement/public_calibration_smoke.npz",
                "/home/sleep/tianyu/DP-ICL/outputs/esa_replacement/public_generation_cache",
            ],
            "used_by_round21": False,
            "reason": "Partial, smoke-only, or not self-describing evaluation data.",
        },
    ]


def nested_indices(count: int, seed: int, dataset: str, query: int) -> np.ndarray:
    material = hashlib.sha256(f"{seed}:{dataset}:{query}".encode()).digest()
    local_seed = int.from_bytes(material[:8], "little")
    permutation = np.random.default_rng(local_seed).permutation(np.arange(1, count))
    return np.concatenate(([0], permutation))


def rouge_values(
    scorer: rouge_scorer.RougeScorer,
    reference: str,
    texts: list[str],
) -> np.ndarray:
    rows = []
    for text in texts:
        scores = scorer.score(reference, text)
        rows.append([100 * scores[name].fmeasure for name in METRICS])
    return np.asarray(rows, dtype=np.float64)


def rouge_utility_matrix(
    scorer: rouge_scorer.RougeScorer,
    teachers: list[str],
    candidates: list[str],
) -> np.ndarray:
    values = np.empty((len(teachers), len(candidates)), dtype=np.float32)
    for teacher, text in enumerate(teachers):
        for candidate, summary in enumerate(candidates):
            values[teacher, candidate] = scorer.score(text, summary)["rougeL"].fmeasure
    return values


class BertScoreMetrics:
    def __init__(
        self,
        model_path: str,
        device: str,
        cache_dir: Path,
        batch_size: int,
    ):
        from bert_score import BERTScorer

        self.scorer = BERTScorer(
            model_type=model_path,
            num_layers=6,
            batch_size=batch_size,
            device=device,
            rescale_with_baseline=False,
        )
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def query_matrices(self, row: QueryData) -> dict[str, np.ndarray]:
        path = self.cache_dir / f"{row.dataset}_{row.query_index:04d}.npz"
        fingerprint = json_digest([
            row.private_texts, row.public_texts, row.candidate_texts, row.reference,
        ])
        if path.is_file():
            with np.load(path, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) != fingerprint:
                    raise ValueError(f"{row.dataset} query {row.query_index}: BERTScore cache mismatch.")
                return {
                    key: cached[key].astype(np.float64)
                    for key in cached.files if key != "fingerprint"
                }

        def matrix(teachers: list[str]) -> np.ndarray:
            refs = [
                teacher
                for teacher in teachers
                for _candidate in row.candidate_texts
            ]
            cands = row.candidate_texts * len(teachers)
            _precision, _recall, f1 = self.scorer.score(cands, refs)
            return f1.numpy().reshape(len(teachers), len(row.candidate_texts))

        private = matrix(row.private_texts)
        public = matrix(row.public_texts)
        _p, _r, candidate_reference = self.scorer.score(
            row.candidate_texts, [row.reference] * len(row.candidate_texts)
        )
        direct_texts = [row.zero_text] + row.private_texts + row.public_texts
        _p, _r, direct_reference = self.scorer.score(
            direct_texts, [row.reference] * len(direct_texts)
        )
        result = {
            "private": private,
            "public": public,
            "candidate_reference": candidate_reference.numpy(),
            "direct_reference": direct_reference.numpy(),
        }
        np.savez_compressed(path, fingerprint=np.asarray(fingerprint), **result)
        return result


def method_functions() -> dict[str, Callable[[np.ndarray, np.ndarray], AggregationResult]]:
    functions = {
        "mean_embedding": mean_embedding,
        "majority_voting": majority_voting,
        "borda_count": borda_count,
        "reciprocal_rank_fusion": reciprocal_rank_fusion,
        "confidence_weighted": confidence_weighted,
    }
    for temperature in TEMPERATURES:
        functions[f"soft_voting_t{temperature:g}"] = (
            lambda teachers, candidates, value=temperature:
            soft_voting(teachers, candidates, value)
        )
    return functions


def result_record(
    result: AggregationResult,
    candidate_indices: np.ndarray,
    rouge: np.ndarray,
    bert: np.ndarray,
) -> dict:
    local = result.selected_index
    original = int(candidate_indices[local])
    return {
        "selected_index": original,
        "rouge1": float(rouge[local, 0]),
        "rouge2": float(rouge[local, 1]),
        "rougeL": float(rouge[local, 2]),
        "bertscore": float(100 * bert[local]),
        "selection_confidence": result.confidence,
        "top1_top2_margin": result.top1_top2_margin,
    }


def _teacher_contributions(similarities: np.ndarray, name: str) -> np.ndarray:
    teachers, candidates = similarities.shape
    if name == "mean_embedding":
        return similarities
    if name == "majority_voting":
        picks = similarities.argmax(axis=1)
        return np.eye(candidates, dtype=np.float64)[picks]
    if name.startswith("soft_voting_t"):
        temperature = float(name.rsplit("t", 1)[1])
        logits = similarities / temperature
        logits -= logits.max(axis=1, keepdims=True)
        values = np.exp(logits)
        return values / values.sum(axis=1, keepdims=True)
    order = np.argsort(-similarities, axis=1, kind="stable")
    ranks = np.empty_like(similarities)
    rows = np.arange(teachers)[:, None]
    ranks[rows, order] = np.arange(1, candidates + 1)
    if name == "borda_count":
        return candidates - ranks
    if name == "reciprocal_rank_fusion":
        return 1.0 / (60.0 + ranks)
    raise KeyError(name)


def _world_scores(
    masks: np.ndarray,
    private_embeddings: np.ndarray,
    public_embeddings: np.ndarray,
    candidates: np.ndarray,
    private_rouge: np.ndarray,
    public_rouge: np.ndarray,
    private_bert: np.ndarray,
    public_bert: np.ndarray,
) -> dict[str, np.ndarray]:
    private_sim = private_embeddings @ candidates.T
    public_sim = public_embeddings @ candidates.T

    def combine(private: np.ndarray, public: np.ndarray) -> np.ndarray:
        return public.sum(axis=0) + masks @ (private - public)

    scores = {}
    for name in method_functions():
        if name == "confidence_weighted":
            def weighted_parts(similarities):
                top_two = np.partition(similarities, -2, axis=1)[:, -2:]
                weights = top_two[:, 1] - top_two[:, 0]
                weights = np.where(weights > 0, weights, 0)
                return weights[:, None] * similarities, weights

            private_numerator, private_weight = weighted_parts(private_sim)
            public_numerator, public_weight = weighted_parts(public_sim)
            numerator = combine(private_numerator, public_numerator)
            denominator = combine(
                private_weight[:, None], public_weight[:, None]
            )
            fallback = combine(private_sim, public_sim)
            scores[name] = np.divide(
                numerator,
                denominator,
                out=fallback,
                where=denominator > 0,
            )
        else:
            scores[name] = combine(
                _teacher_contributions(private_sim, name),
                _teacher_contributions(public_sim, name),
            )
    scores["rougeL_mbr"] = combine(private_rouge, public_rouge)
    scores["bertscore_mbr"] = combine(private_bert, public_bert)
    return scores


def evaluate_query(
    row: QueryData,
    scorer: rouge_scorer.RougeScorer,
    bert: BertScoreMetrics,
    pool_size: int,
    seed: int,
) -> tuple[dict[str, dict], dict]:
    order = nested_indices(len(row.candidate_texts), seed, row.dataset, row.query_index)
    indices = order[:pool_size]
    candidate_texts = [row.candidate_texts[int(index)] for index in indices]
    candidates = row.candidate_embeddings[indices]
    cache_key = (row.dataset, row.query_index)
    if cache_key not in _ROUGE_CACHE:
        _ROUGE_CACHE[cache_key] = {
            "candidate": rouge_values(scorer, row.reference, row.candidate_texts),
            "private_utility": rouge_utility_matrix(
                scorer, row.private_texts, row.candidate_texts
            ),
            "public_utility": rouge_utility_matrix(
                scorer, row.public_texts, row.candidate_texts
            ),
            "private_reference": rouge_values(
                scorer, row.reference, row.private_texts
            ),
            "zero_reference": rouge_values(
                scorer, row.reference, [row.zero_text]
            ),
        }
    rouge_cache = _ROUGE_CACHE[cache_key]
    candidate_rouge = rouge_cache["candidate"][indices]
    bert_values = bert.query_matrices(row)
    candidate_bert = bert_values["candidate_reference"][indices]
    private_rouge_util = rouge_cache["private_utility"][:, indices]
    public_rouge_util = rouge_cache["public_utility"][:, indices]
    private_bert_util = bert_values["private"][:, indices]
    public_bert_util = bert_values["public"][:, indices]
    methods = method_functions()
    results: dict[str, dict] = {}

    zero_rouge = rouge_cache["zero_reference"][0]
    results["zero_shot"] = {
        "selected_index": -1,
        "rouge1": float(zero_rouge[0]),
        "rouge2": float(zero_rouge[1]),
        "rougeL": float(zero_rouge[2]),
        "bertscore": float(100 * bert_values["direct_reference"][0]),
        "selection_confidence": 0.0,
        "top1_top2_margin": 0.0,
    }

    self_consistency = candidate_self_consistency(candidates)
    results["public_fewshot_centroid"] = result_record(
        self_consistency, indices, candidate_rouge, candidate_bert
    )
    results["candidate_self_consistency"] = dict(results["public_fewshot_centroid"])
    results["prior_mean_candidate"] = dict(results["public_fewshot_centroid"])
    random_local = int(
        np.random.default_rng(
            [seed, row.query_index, pool_size, 0 if row.dataset == "samsum_dev" else 1]
        ).integers(pool_size)
    )
    random_scores = np.zeros(pool_size)
    random_scores[random_local] = 1
    results["random_candidate"] = result_record(
        AggregationResult(random_local, random_scores, 0.0, 1.0),
        indices, candidate_rouge, candidate_bert,
    )

    for prefix, teachers, rouge_util, bert_util in (
        ("public", row.public_embeddings, public_rouge_util, public_bert_util),
        ("private", row.private_embeddings, private_rouge_util, private_bert_util),
    ):
        for name, function in methods.items():
            results[f"{prefix}_{name}"] = result_record(
                function(teachers, candidates),
                indices, candidate_rouge, candidate_bert,
            )
        results[f"{prefix}_rougeL_mbr"] = result_record(
            utility_mbr(rouge_util), indices, candidate_rouge, candidate_bert
        )
        results[f"{prefix}_bertscore_mbr"] = result_record(
            utility_mbr(bert_util), indices, candidate_rouge, candidate_bert
        )

    score_matrices = _world_scores(
        row.masks,
        row.private_embeddings,
        row.public_embeddings,
        candidates,
        private_rouge_util,
        public_rouge_util,
        private_bert_util,
        public_bert_util,
    )
    world_selections: dict[str, list[int]] = {}
    for name, scores in score_matrices.items():
        local_picks = scores.argmax(axis=1)
        original_picks = indices[local_picks]
        world_selections[name] = original_picks.astype(int).tolist()
        if pool_size > 1:
            ordered = np.sort(scores, axis=1)
            margins = ordered[:, -1] - ordered[:, -2]
            scales = ordered[:, -1] - ordered[:, 0]
            confidence = np.divide(
                margins, scales, out=np.zeros_like(margins), where=scales > 0
            )
        else:
            margins = np.full(len(scores), np.inf)
            confidence = np.ones(len(scores))
        results[f"replacement_{name}"] = {
            "rouge1": float(candidate_rouge[local_picks, 0].mean()),
            "rouge2": float(candidate_rouge[local_picks, 1].mean()),
            "rougeL": float(candidate_rouge[local_picks, 2].mean()),
            "bertscore": float(100 * candidate_bert[local_picks].mean()),
            "selection_confidence": float(confidence.mean()),
            "top1_top2_margin": float(margins.mean()),
        }
        results[f"replacement_{name}"]["selected_index"] = -2

    oracle = int(candidate_rouge[:, 2].argmax())
    oracle_scores = np.zeros(pool_size)
    oracle_scores[oracle] = 1
    results["candidate_oracle"] = result_record(
        AggregationResult(oracle, oracle_scores, 1.0, 1.0),
        indices, candidate_rouge, candidate_bert,
    )

    private_reference_rouge = rouge_cache["private_reference"]
    best_teacher = int(private_reference_rouge[:, 2].argmax())
    best_teacher_pick = int((row.private_embeddings[best_teacher] @ candidates.T).argmax())
    best_scores = np.zeros(pool_size)
    best_scores[best_teacher_pick] = 1
    results["best_individual_teacher_oracle"] = result_record(
        AggregationResult(best_teacher_pick, best_scores, 1.0, 1.0),
        indices, candidate_rouge, candidate_bert,
    )
    direct_bert = bert_values["direct_reference"][1:1 + len(row.private_texts)]
    results["direct_private_4shot"] = {
        "selected_index": -3,
        "rouge1": float(private_reference_rouge[:, 0].mean()),
        "rouge2": float(private_reference_rouge[:, 1].mean()),
        "rougeL": float(private_reference_rouge[:, 2].mean()),
        "bertscore": float(100 * direct_bert.mean()),
        "selection_confidence": 0.0,
        "top1_top2_margin": 0.0,
    }

    private_picks = (row.private_embeddings @ candidates.T).argmax(axis=1)
    world_picks = np.asarray(world_selections["mean_embedding"])
    counts = np.bincount(world_picks, minlength=len(row.candidate_texts)).astype(float)
    probabilities = counts[counts > 0] / counts.sum()
    entropy = float(-(probabilities * np.log(probabilities)).sum())
    unique_count = len({" ".join(text.casefold().split()) for text in candidate_texts})
    pairwise = candidates @ candidates.T
    upper = pairwise[np.triu_indices(pool_size, 1)] if pool_size > 1 else np.asarray([1.0])
    private_mean = results["private_mean_embedding"]
    diagnostics = {
        "dataset": row.dataset,
        "query_index": row.query_index,
        "query_id": row.query_id,
        "pool_size": pool_size,
        "candidate_count": len(candidate_texts),
        "unique_candidate_count": unique_count,
        "candidate_duplication_rate": 1 - unique_count / len(candidate_texts),
        "mean_pairwise_semantic_similarity": float(upper.mean()),
        "teacher_disagreement_rate": float(1 - np.bincount(
            private_picks, minlength=pool_size
        ).max() / len(private_picks)),
        "world_disagreement_rate": float(1 - counts.max() / counts.sum()),
        "candidate_selection_entropy": entropy,
        "effective_candidate_support_size": float(math.exp(entropy)),
        "top1_top2_similarity_margin": private_mean["top1_top2_margin"],
        "oracle_rougeL": results["candidate_oracle"]["rougeL"],
        "selected_rougeL": private_mean["rougeL"],
        "selection_regret": (
            results["candidate_oracle"]["rougeL"] - private_mean["rougeL"]
        ),
        "private_public_selection_disagreement": (
            results["private_mean_embedding"]["selected_index"]
            != results["public_mean_embedding"]["selected_index"]
        ),
        "anchor_description": row.anchor_description,
    }
    return results, diagnostics


def method_group(name: str) -> str:
    if name in REFERENCE_METHODS or name in {"direct_private_4shot", "prior_mean_candidate"}:
        return "D"
    if name.startswith("replacement_"):
        return "C"
    if name.startswith("private_"):
        return "B"
    return "A"


def matched_public_name(private_or_world: str) -> str | None:
    if private_or_world.startswith("private_"):
        return "public_" + private_or_world[len("private_"):]
    if private_or_world.startswith("replacement_"):
        return "public_" + private_or_world[len("replacement_"):]
    return None


def bootstrap_comparison(
    left: np.ndarray,
    right: np.ndarray,
    repeats: int,
    seed: int,
) -> dict:
    delta = np.asarray(left) - np.asarray(right)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(delta), size=(repeats, len(delta)))
    sampled = delta[indices].mean(axis=1)
    tolerance = 1e-12
    p_value = min(
        1.0,
        2 * min(
            (np.count_nonzero(sampled <= 0) + 1) / (repeats + 1),
            (np.count_nonzero(sampled >= 0) + 1) / (repeats + 1),
        ),
    )
    return {
        "mean_difference": float(delta.mean()),
        "ci_low": float(np.quantile(sampled, 0.025)),
        "ci_high": float(np.quantile(sampled, 0.975)),
        "wins": int(np.count_nonzero(delta > tolerance)),
        "ties": int(np.count_nonzero(np.abs(delta) <= tolerance)),
        "losses": int(np.count_nonzero(delta < -tolerance)),
        "queries": len(delta),
        "bootstrap_p_value": float(p_value),
    }


def holm_adjust(rows: list[dict]) -> None:
    eligible = [
        (index, row["bootstrap_p_value"])
        for index, row in enumerate(rows)
        if row["comparison_family"] == "matched_private_public"
    ]
    ordered = sorted(eligible, key=lambda item: item[1])
    running = 0.0
    total = len(ordered)
    for rank, (index, value) in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * value)
        running = max(running, adjusted)
        rows[index]["holm_adjusted_p_value"] = running
    for row in rows:
        row.setdefault("holm_adjusted_p_value", None)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    columns = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    all_rows: list[dict],
    diagnostics: list[dict],
    args,
    inventory: list[dict],
) -> dict:
    comparison_rows = []
    statistical_rows = []
    per_query_lookup: dict[tuple[str, int, str], list[float]] = {}
    grouped: dict[tuple[str, int, str], list[dict]] = {}
    for row in all_rows:
        grouped.setdefault((row["dataset"], row["pool_size"], row["method"]), []).append(row)
    for (dataset, pool_size, method), rows in sorted(grouped.items()):
        entry = {
            "dataset": dataset,
            "pool_size": pool_size,
            "method": method,
            "group": method_group(method),
            "uses_reference_for_selection": method in REFERENCE_METHODS,
            "rouge1": float(np.mean([row["rouge1"] for row in rows])),
            "rouge2": float(np.mean([row["rouge2"] for row in rows])),
            "rougeL": float(np.mean([row["rougeL"] for row in rows])),
            "bertscore": float(np.mean([row["bertscore"] for row in rows])),
            "selection_confidence": float(np.mean([
                row["selection_confidence"] for row in rows
            ])),
            "top1_top2_margin": float(np.mean([
                row["top1_top2_margin"] for row in rows
            ])),
        }
        comparison_rows.append(entry)
        per_query_lookup[(dataset, pool_size, method)] = [row["rougeL"] for row in rows]

    for dataset in sorted({row["dataset"] for row in all_rows}):
        pool_size = 100
        methods = sorted(
            method for key_dataset, key_pool, method in per_query_lookup
            if key_dataset == dataset and key_pool == pool_size
        )
        for method in methods:
            matched = matched_public_name(method)
            targets = []
            if matched in methods:
                targets.append(("matched_private_public", matched))
            if method.startswith(("private_", "replacement_")):
                targets.extend([
                    ("private_vs_zero", "zero_shot"),
                    ("private_vs_public_centroid", "public_fewshot_centroid"),
                ])
            for family, baseline in targets:
                result = bootstrap_comparison(
                    np.asarray(per_query_lookup[(dataset, pool_size, method)]),
                    np.asarray(per_query_lookup[(dataset, pool_size, baseline)]),
                    args.bootstrap,
                    args.seed + len(statistical_rows),
                )
                statistical_rows.append({
                    "dataset": dataset,
                    "pool_size": pool_size,
                    "comparison_family": family,
                    "method": method,
                    "baseline": baseline,
                    **result,
                    "exploratory": True,
                })

        public_methods = [
            method for method in methods
            if method_group(method) == "A" and method not in REFERENCE_METHODS
        ]
        private_methods = [
            method for method in methods
            if method.startswith("private_") and method not in REFERENCE_METHODS
        ]
        public_best = max(
            public_methods,
            key=lambda method: np.mean(per_query_lookup[(dataset, pool_size, method)]),
        )
        private_best = max(
            private_methods,
            key=lambda method: np.mean(per_query_lookup[(dataset, pool_size, method)]),
        )
        result = bootstrap_comparison(
            np.asarray(per_query_lookup[(dataset, pool_size, private_best)]),
            np.asarray(per_query_lookup[(dataset, pool_size, public_best)]),
            args.bootstrap,
            args.seed + len(statistical_rows),
        )
        statistical_rows.append({
            "dataset": dataset,
            "pool_size": pool_size,
            "comparison_family": "best_public_vs_best_private",
            "method": private_best,
            "baseline": public_best,
            **result,
            "exploratory": True,
        })

    holm_adjust(statistical_rows)
    write_csv(args.output / "aggregation_comparison.csv", comparison_rows)
    write_csv(args.output / "candidate_diagnostics.csv", diagnostics)
    write_csv(args.output / "statistical_comparison.csv", statistical_rows)

    dataset_summaries = {}
    for dataset in sorted({row["dataset"] for row in comparison_rows}):
        main = [
            row for row in comparison_rows
            if row["dataset"] == dataset and row["pool_size"] == 100
            and not row["uses_reference_for_selection"]
        ]
        public = [row for row in main if row["group"] == "A"]
        private = [row for row in main if row["group"] == "B"]
        world = [row for row in main if row["group"] == "C"]
        oracle = next(
            row for row in comparison_rows
            if row["dataset"] == dataset and row["pool_size"] == 100
            and row["method"] == "candidate_oracle"
        )
        best_public = max(public, key=lambda row: row["rougeL"])
        best_private = max(private, key=lambda row: row["rougeL"])
        best_world = max(world, key=lambda row: row["rougeL"])
        matched_stats = [
            row for row in statistical_rows
            if row["dataset"] == dataset
            and row["comparison_family"] == "matched_private_public"
            and row["method"] == best_private["method"]
        ]
        private_gain = matched_stats[0] if matched_stats else None
        oracle_regret = oracle["rougeL"] - max(
            best_public["rougeL"], best_private["rougeL"], best_world["rougeL"]
        )
        if (
            private_gain
            and private_gain["ci_low"] > 0
            and best_private["rougeL"] > best_public["rougeL"]
        ):
            decision = "A"
        elif (
            abs(best_private["rougeL"] - best_public["rougeL"]) < 1
            and min(best_private["rougeL"], best_public["rougeL"])
            > next(row["rougeL"] for row in main if row["method"] == "zero_shot")
        ):
            decision = "B"
        elif oracle_regret > 2:
            decision = "C/E"
        else:
            decision = "D"
        dataset_summaries[dataset] = {
            "best_public": best_public,
            "best_private": best_private,
            "best_replacement_world": best_world,
            "candidate_oracle": oracle,
            "oracle_regret_after_best_method": oracle_regret,
            "best_private_matched_comparison": private_gain,
            "decision_case": decision,
        }

    return {
        "round": 21,
        "objective": (
            "Determine whether private demonstrations contain useful information "
            "that current noiseless aggregation fails to exploit."
        ),
        "bootstrap": {
            "samples": args.bootstrap,
            "unit": "query after averaging over worlds",
            "confidence_interval": 0.95,
            "seed": args.seed,
            "multiple_comparison": (
                "Holm-adjusted bootstrap sign p-values for matched private-public "
                "comparisons; best-method comparisons remain exploratory."
            ),
        },
        "datasets": dataset_summaries,
        "cache_inventory": inventory,
        "limitations": [
            "Round 16 SAMSum candidate pool does not include zero-shot as candidate 0; nested pools preserve its first sampled public-few-shot candidate.",
            "Round 20 DialogSum public pool preserves the greedy public-few-shot candidate, not plain zero-shot.",
            "BERTScore uses the local all-MiniLM-L6-v2 model with six layers and no baseline rescaling.",
            "All method and temperature comparisons are development-only and exploratory.",
        ],
    }


def make_table(summary: dict) -> str:
    lines = [
        "| Dataset | Best public | R-L | Best private | R-L | Best replacement | R-L | Oracle | Regret | Case |",
        "|---|---|---:|---|---:|---|---:|---:|---:|---|",
    ]
    for dataset, value in summary["datasets"].items():
        public = value["best_public"]
        private = value["best_private"]
        world = value["best_replacement_world"]
        lines.append(
            f"| {dataset} | {public['method']} | {public['rougeL']:.2f} | "
            f"{private['method']} | {private['rougeL']:.2f} | "
            f"{world['method']} | {world['rougeL']:.2f} | "
            f"{value['candidate_oracle']['rougeL']:.2f} | "
            f"{value['oracle_regret_after_best_method']:.2f} | "
            f"{value['decision_case']} |"
        )
        comparison = value["best_private_matched_comparison"]
        if comparison:
            lines.append(
                f"\n{dataset} best-private matched gain: "
                f"{comparison['mean_difference']:+.2f} "
                f"[{comparison['ci_low']:+.2f}, {comparison['ci_high']:+.2f}], "
                f"W/T/L {comparison['wins']}/{comparison['ties']}/{comparison['losses']}."
            )
    lines.append(
        "\nCosine MBR is mathematically identical to mean embedding for normalized "
        "embeddings and is not counted as a separate method."
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samsum-cache",
        type=Path,
        default=Path("/home/sleep/tianyu/DP-ICL/outputs/esa_replacement_study"),
    )
    parser.add_argument(
        "--dialogsum-cache",
        type=Path,
        default=Path("/home/sleep/tianyu/DP-ICL/outputs/esa_dialogsum_g1"),
    )
    parser.add_argument(
        "--encoder",
        default=(
            "/home/sleep/.cache/huggingface/hub/"
            "models--sentence-transformers--all-MiniLM-L6-v2/"
            "snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ),
    )
    parser.add_argument("--encoder-device", default="cpu")
    parser.add_argument("--bertscore-device", default="cuda")
    parser.add_argument("--bertscore-batch", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=21073)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.bertscore_batch < 1:
        parser.error("Bootstrap and BERTScore batch counts must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)

    config = {
        "samsum_cache": str(args.samsum_cache.resolve()),
        "dialogsum_cache": str(args.dialogsum_cache.resolve()),
        "encoder": args.encoder,
        "encoder_device": args.encoder_device,
        "bertscore_device": args.bertscore_device,
        "bertscore_model": args.encoder,
        "bertscore_layers": 6,
        "bertscore_batch": args.bertscore_batch,
        "pool_sizes": list(POOL_SIZES),
        "soft_voting_temperatures": list(TEMPERATURES),
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "final_test_used": False,
        "llama_generation_performed": False,
    }
    config_path = args.output / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError("Round 21 output directory contains a different configuration.")
    write_json(config_path, config)

    samsum, samsum_inventory = load_samsum(args.samsum_cache)
    dialogsum, dialogsum_inventory = load_dialogsum(
        args.dialogsum_cache, args.output, args.encoder, args.encoder_device
    )
    inventory = [
        samsum_inventory,
        dialogsum_inventory,
        *supplementary_cache_inventory(),
    ]
    write_json(args.output / "cache_inventory.json", inventory)

    bert = BertScoreMetrics(
        args.encoder,
        args.bertscore_device,
        args.output / "bertscore_cache",
        args.bertscore_batch,
    )
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    all_rows = []
    diagnostics = []
    jsonl_path = args.output / "per_query_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for dataset_rows in (samsum, dialogsum):
            for position, row in enumerate(dataset_rows, 1):
                for pool_size in POOL_SIZES:
                    results, diagnostic = evaluate_query(
                        row, scorer, bert, pool_size, args.seed
                    )
                    diagnostics.append(diagnostic)
                    payload = {
                        "dataset": row.dataset,
                        "query_index": row.query_index,
                        "query_id": row.query_id,
                        "pool_size": pool_size,
                        "methods": results,
                    }
                    jsonl.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    for method, values in results.items():
                        all_rows.append({
                            "dataset": row.dataset,
                            "query_index": row.query_index,
                            "query_id": row.query_id,
                            "pool_size": pool_size,
                            "method": method,
                            "uses_reference_for_selection": method in REFERENCE_METHODS,
                            **values,
                        })
                print(
                    f"Completed {row.dataset} {position}/{len(dataset_rows)}",
                    flush=True,
                )

    summary = summarize(all_rows, diagnostics, args, inventory)
    write_json(args.output / "summary.json", summary)
    (args.output / "table.md").write_text(make_table(summary), encoding="utf-8")
    print(make_table(summary), flush=True)


if __name__ == "__main__":
    main()
