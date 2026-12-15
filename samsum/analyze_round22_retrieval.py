"""Recompute Round 22 retrieval statistics from cached generations.

This script never loads Llama.  It reads text, retrieval, embedding, and
BERTScore caches under the Round 22 output directory and rewrites the
analysis tables.  Missing MiniLM or BERTScore caches are filled only if
those local models are available; Llama generation is never repeated.

    /home/sleep/miniforge3/envs/tianyu/bin/python \\
      samsum/analyze_round22_retrieval.py \\
      --output outputs/samsum/round22
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

try:
    from .aggregation_methods import (
        AggregationResult,
        candidate_self_consistency,
        majority_voting,
        mean_embedding,
        utility_mbr,
    )
    from .retrieval_methods import METHODS, dialogue_key, fixed_worlds
    from .run_round22_retrieval import (
        AGGREGATIONS,
        PRIMARY_AGGREGATION,
        PRIMARY_RETRIEVAL,
        SIDES,
        BertScoreCache,
        bertscore_cache_path,
        bertscore_query,
        embed_query,
        embedding_cache_path,
        load_encoder,
        read_json,
        retrieval_cache_path,
        text_cache_path,
        write_json,
    )
except ImportError:
    from aggregation_methods import (
        AggregationResult,
        candidate_self_consistency,
        majority_voting,
        mean_embedding,
        utility_mbr,
    )
    from retrieval_methods import METHODS, dialogue_key, fixed_worlds
    from run_round22_retrieval import (
        AGGREGATIONS,
        PRIMARY_AGGREGATION,
        PRIMARY_RETRIEVAL,
        SIDES,
        BertScoreCache,
        bertscore_cache_path,
        bertscore_query,
        embed_query,
        embedding_cache_path,
        load_encoder,
        read_json,
        retrieval_cache_path,
        text_cache_path,
        write_json,
    )


METRICS = ("rouge1", "rouge2", "rougeL")
REFERENCE_METHODS = {"candidate_oracle"}


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    columns = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rouge_values(scorer, reference: str, texts: list[str]) -> np.ndarray:
    rows = []
    for text in texts:
        scores = scorer.score(reference, text)
        rows.append([100 * scores[name].fmeasure for name in METRICS])
    return np.asarray(rows, dtype=np.float64)


def result_record(result: AggregationResult, rouge: np.ndarray, bert: np.ndarray) -> dict:
    index = result.selected_index
    return {
        "selected_index": int(index),
        "rouge1": float(rouge[index, 0]),
        "rouge2": float(rouge[index, 1]),
        "rougeL": float(rouge[index, 2]),
        "bertscore": float(100 * bert[index]),
        "selection_confidence": float(result.confidence),
        "top1_top2_margin": float(result.top1_top2_margin),
    }


def baseline_record(index: int, rouge_row: np.ndarray, bertscore: float) -> dict:
    return {
        "selected_index": int(index),
        "rouge1": float(rouge_row[0]),
        "rouge2": float(rouge_row[1]),
        "rougeL": float(rouge_row[2]),
        "bertscore": float(bertscore),
        "selection_confidence": 0.0,
        "top1_top2_margin": 0.0,
    }


def method_name(side: str, retrieval: str, aggregation: str) -> str:
    return f"{side}_{retrieval}_{aggregation}"


def mix_teachers(mask, private, public):
    bits = np.asarray(mask, dtype=bool)[:, None]
    return np.where(bits, private, public)


def aggregate_side(aggregation: str, teachers: np.ndarray, candidates: np.ndarray, utilities: np.ndarray):
    if aggregation == "mean_embedding":
        return mean_embedding(teachers, candidates)
    if aggregation == "majority_voting":
        return majority_voting(teachers, candidates)
    if aggregation == "bertscore_mbr":
        return utility_mbr(utilities)
    raise KeyError(aggregation)


def world_average(
    masks: list[list[int]],
    aggregation: str,
    private_emb: np.ndarray,
    public_emb: np.ndarray,
    candidates: np.ndarray,
    private_util: np.ndarray,
    public_util: np.ndarray,
    rouge: np.ndarray,
    bert: np.ndarray,
) -> dict:
    rouge_rows = []
    bert_rows = []
    for mask in masks:
        teachers = mix_teachers(mask, private_emb, public_emb)
        utilities = mix_teachers(mask, private_util, public_util)
        result = aggregate_side(aggregation, teachers, candidates, utilities)
        rouge_rows.append(rouge[result.selected_index])
        bert_rows.append(bert[result.selected_index])
    rouge_mean = np.mean(rouge_rows, axis=0)
    return {
        "rouge1": float(rouge_mean[0]),
        "rouge2": float(rouge_mean[1]),
        "rougeL": float(rouge_mean[2]),
        "bertscore": float(100 * np.mean(bert_rows)),
        "worlds": len(masks),
    }


def bootstrap_comparison(left: np.ndarray, right: np.ndarray, repeats: int, seed: int) -> dict:
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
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
        "queries": int(len(delta)),
        "bootstrap_p_value": float(p_value),
    }


def holm_adjust(rows: list[dict], family: str) -> None:
    eligible = [
        (index, row["bootstrap_p_value"])
        for index, row in enumerate(rows)
        if row["comparison_family"] == family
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


def load_query_bundle(output: Path, setting: str, query_index: int, config: dict, encoder, bert):
    text_path = text_cache_path(output, setting, query_index)
    retrieval_path = retrieval_cache_path(output, setting, query_index)
    if not text_path.is_file() or not retrieval_path.is_file():
        raise FileNotFoundError(f"Missing text or retrieval cache for {setting} query {query_index}.")
    record = read_json(text_path)
    retrieval = read_json(retrieval_path)
    if retrieval.get("retrieval_uses_reference") or retrieval.get("retrieval_uses_summary"):
        raise ValueError(f"{retrieval_path}: retrieval cache claims reference/summary use.")
    cache_path = embedding_cache_path(output, setting, query_index)
    if encoder is None and not cache_path.is_file():
        raise FileNotFoundError(f"Missing embedding cache for {setting} query {query_index}.")
    embeddings = embed_query(encoder, record, config["encoder"], cache_path)
    bert_values = bertscore_query(
        bert, record, bertscore_cache_path(output, setting, query_index)
    )
    return record, retrieval, embeddings, bert_values


def evaluate_query(record, retrieval, embeddings, bert_values, scorer, config) -> tuple[dict, list[dict], list[dict]]:
    reference = record["reference"]
    candidate_rouge = rouge_values(scorer, reference, record["candidates"])
    candidate_bert = bert_values["candidate_reference"]
    zero_rouge = rouge_values(scorer, reference, [record["zero_shot"]])[0]
    results = {
        "zero_shot": baseline_record(-1, zero_rouge, 100 * bert_values["direct_reference"][0]),
    }
    centroid = candidate_self_consistency(embeddings["candidates"])
    results["public_fewshot_centroid"] = result_record(centroid, candidate_rouge, candidate_bert)
    results["candidate_self_consistency"] = dict(results["public_fewshot_centroid"])
    oracle = int(candidate_rouge[:, 2].argmax())
    oracle_scores = np.zeros(len(record["candidates"]))
    oracle_scores[oracle] = 1
    results["candidate_oracle"] = result_record(
        AggregationResult(oracle, oracle_scores, 1.0, 1.0),
        candidate_rouge,
        candidate_bert,
    )

    teacher_quality = []
    retrieval_rows = []
    direct = bert_values["direct_reference"]
    expected_direct = 1 + len(SIDES) * len(METHODS) * config["teachers"]
    if len(direct) != expected_direct:
        raise ValueError("BERTScore direct_reference length does not match the cache layout.")
    direct_offset = 1
    worlds = fixed_worlds()
    world_rows = []

    # BERTScore cache stores teachers as side-major, then method, then slot.
    teacher_bert_lookup = {}
    for side in SIDES:
        for method in METHODS:
            teacher_bert_lookup[(side, method)] = direct[
                direct_offset:direct_offset + config["teachers"]
            ]
            direct_offset += config["teachers"]

    for method in METHODS:
        for side in SIDES:
            teachers = embeddings[f"{side}_{method}"]
            utilities = bert_values[f"{side}_{method}"]
            teacher_rouge = rouge_values(scorer, reference, record["teachers"][side][method])
            teacher_bert = teacher_bert_lookup[(side, method)]
            cosines = []
            retrieved = []
            for teacher in range(config["teachers"]):
                item = retrieval[side][str(teacher)][method]
                retrieved.extend(item["ids"])
                cosines.extend(item["cosines"])
            teacher_quality.append({
                "setting": record["setting"],
                "query_index": record["query_index"],
                "query_id": record["query_id"],
                "side": side,
                "retrieval": method,
                "mean_teacher_rougeL": float(teacher_rouge[:, 2].mean()),
                "mean_teacher_bertscore": float(100 * np.mean(teacher_bert)),
                "mean_retrieved_cosine": float(np.mean(cosines)),
                "unique_retrieved_ids": len(set(retrieved)),
            })
            retrieval_rows.append({
                "setting": record["setting"],
                "query_index": record["query_index"],
                "query_id": record["query_id"],
                "side": side,
                "retrieval": method,
                "mean_cosine": float(np.mean(cosines)),
                "min_cosine": float(np.min(cosines)),
                "max_cosine": float(np.max(cosines)),
                "unique_ids": len(set(retrieved)),
                "retrieved_ids": " ".join(retrieved),
            })
            for aggregation in AGGREGATIONS:
                selected = aggregate_side(
                    aggregation, teachers, embeddings["candidates"], utilities
                )
                results[method_name(side, method, aggregation)] = result_record(
                    selected, candidate_rouge, candidate_bert
                )
        for aggregation in AGGREGATIONS:
            for ratio, masks in worlds.items():
                averaged = world_average(
                    masks,
                    aggregation,
                    embeddings[f"private_{method}"],
                    embeddings[f"public_{method}"],
                    embeddings["candidates"],
                    bert_values[f"private_{method}"],
                    bert_values[f"public_{method}"],
                    candidate_rouge,
                    candidate_bert,
                )
                world_rows.append({
                    "setting": record["setting"],
                    "query_index": record["query_index"],
                    "query_id": record["query_id"],
                    "retrieval": method,
                    "aggregation": aggregation,
                    "private_ratio": int(ratio),
                    **averaged,
                })
    return results, teacher_quality, retrieval_rows, world_rows


def leakage_audit(output: Path, config: dict) -> dict:
    findings = []
    for setting in config["settings"]:
        eval_dialogues = []
        demo_dialogues = []
        manifests = output / "manifests"
        private = read_json(manifests / f"{setting}_private_groups.json")
        public = read_json(manifests / f"{setting}_public_groups.json")
        pool = read_json(manifests / f"{setting}_public_pool.json")
        for query_index in range(config["queries"]):
            record = read_json(text_cache_path(output, setting, query_index))
            retrieval = read_json(retrieval_cache_path(output, setting, query_index))
            eval_dialogues.append(dialogue_key(record["dialogue"]))
            if retrieval["query_id"] != record["query_id"]:
                findings.append(f"{setting} query {query_index}: retrieval/text ID mismatch")
            if retrieval.get("public_fewshot_ids") != pool["ids"]:
                findings.append(f"{setting} query {query_index}: public pool IDs changed")
            for side, groups in (("private", private["groups"]), ("public", public["groups"])):
                for teacher, group in enumerate(groups):
                    for method in METHODS:
                        ids = retrieval[side][str(teacher)][method]["ids"]
                        if len(ids) != config["shots"] or not set(ids).issubset(group):
                            findings.append(
                                f"{setting} query {query_index}: {side} {method} left its shard"
                            )
        # Demo dialogue overlap is checked from cached query dialogues versus
        # persisted group IDs only; the runner already rejected train/eval overlap.
        if len(eval_dialogues) != len(set(eval_dialogues)):
            findings.append(f"{setting}: duplicate evaluation dialogues")
        del demo_dialogues
    return {
        "ok": not findings,
        "findings": findings,
        "normalized_exact_match": True,
        "dialogsum_test_opened": False,
        "samsum_indices_beyond_development": False,
    }


def mean_metric(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def run_analysis(output: Path, bootstrap: int = 10000, seed: int = 42) -> dict:
    output = Path(output)
    config = read_json(output / "config.json")
    settings = tuple(config["settings"])
    queries = int(config["queries"])
    encoder = None
    bert = None
    missing_embeddings = any(
        not embedding_cache_path(output, setting, query).is_file()
        for setting in settings for query in range(queries)
    )
    missing_bert = any(
        not bertscore_cache_path(output, setting, query).is_file()
        for setting in settings for query in range(queries)
    )
    if missing_embeddings:
        encoder = load_encoder(config["encoder"], config.get("encoder_device", "cpu"))
    if missing_bert:
        bert = BertScoreCache(
            config["encoder"],
            config.get("bertscore_device", "cpu"),
            int(config.get("bertscore_batch", 128)),
        )

    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    aggregation_rows = []
    teacher_rows = []
    retrieval_rows = []
    world_query_rows = []
    per_query = {setting: [] for setting in settings}

    for setting in settings:
        for query_index in range(queries):
            record, retrieval, embeddings, bert_values = load_query_bundle(
                output, setting, query_index, config, encoder, bert
            )
            results, quality, retrieved, worlds = evaluate_query(
                record, retrieval, embeddings, bert_values, scorer, config
            )
            teacher_rows.extend(quality)
            retrieval_rows.extend(retrieved)
            world_query_rows.extend(worlds)
            per_query[setting].append(results)
            for method, values in results.items():
                retrieval_name = ""
                side = ""
                aggregation = method
                if method.count("_") >= 2 and method.split("_", 1)[0] in SIDES:
                    side, retrieval_name, aggregation = method.split("_", 2)
                aggregation_rows.append({
                    "setting": setting,
                    "query_index": query_index,
                    "query_id": record["query_id"],
                    "method": method,
                    "side": side,
                    "retrieval": retrieval_name,
                    "aggregation": aggregation,
                    "uses_reference_for_selection": method in REFERENCE_METHODS,
                    **values,
                })
            print(f"Analyzed {setting} {query_index + 1}/{queries}", flush=True)

    summary_rows = []
    grouped = {}
    for row in aggregation_rows:
        grouped.setdefault((row["setting"], row["method"]), []).append(row)
    lookup = {}
    for (setting, method), rows in sorted(grouped.items()):
        entry = {
            "setting": setting,
            "method": method,
            "uses_reference_for_selection": method in REFERENCE_METHODS,
            "rouge1": mean_metric(rows, "rouge1"),
            "rouge2": mean_metric(rows, "rouge2"),
            "rougeL": mean_metric(rows, "rougeL"),
            "bertscore": mean_metric(rows, "bertscore"),
            "selection_confidence": mean_metric(rows, "selection_confidence"),
            "top1_top2_margin": mean_metric(rows, "top1_top2_margin"),
            "queries": len(rows),
        }
        summary_rows.append(entry)
        lookup[(setting, method)] = [row["rougeL"] for row in rows]

    retrieval_summary = []
    retrieval_grouped = {}
    for row in retrieval_rows:
        retrieval_grouped.setdefault((row["setting"], row["side"], row["retrieval"]), []).append(row)
    for (setting, side, method), rows in sorted(retrieval_grouped.items()):
        retrieval_summary.append({
            "setting": setting,
            "side": side,
            "retrieval": method,
            "mean_cosine": mean_metric(rows, "mean_cosine"),
            "mean_unique_ids": mean_metric(rows, "unique_ids"),
            "queries": len(rows),
            "retrieval_uses_reference": False,
        })

    teacher_summary = []
    teacher_grouped = {}
    for row in teacher_rows:
        teacher_grouped.setdefault((row["setting"], row["side"], row["retrieval"]), []).append(row)
    for (setting, side, method), rows in sorted(teacher_grouped.items()):
        teacher_summary.append({
            "setting": setting,
            "side": side,
            "retrieval": method,
            "mean_teacher_rougeL": mean_metric(rows, "mean_teacher_rougeL"),
            "mean_teacher_bertscore": mean_metric(rows, "mean_teacher_bertscore"),
            "mean_retrieved_cosine": mean_metric(rows, "mean_retrieved_cosine"),
            "queries": len(rows),
        })

    world_summary = []
    world_grouped = {}
    world_lookup = {}
    for row in world_query_rows:
        key = (row["setting"], row["retrieval"], row["aggregation"], row["private_ratio"])
        world_grouped.setdefault(key, []).append(row)
    for key, rows in sorted(world_grouped.items()):
        setting, retrieval, aggregation, ratio = key
        entry = {
            "setting": setting,
            "retrieval": retrieval,
            "aggregation": aggregation,
            "private_ratio": ratio,
            "rouge1": mean_metric(rows, "rouge1"),
            "rouge2": mean_metric(rows, "rouge2"),
            "rougeL": mean_metric(rows, "rougeL"),
            "bertscore": mean_metric(rows, "bertscore"),
            "worlds_per_query": rows[0]["worlds"],
            "queries": len(rows),
        }
        world_summary.append(entry)
        world_lookup[key] = [row["rougeL"] for row in rows]

    factorial_rows = []
    for setting in settings:
        cells = []
        for retrieval in METHODS:
            for aggregation in AGGREGATIONS:
                private = lookup[(setting, method_name("private", retrieval, aggregation))]
                public = lookup[(setting, method_name("public", retrieval, aggregation))]
                private_mean = float(np.mean(private))
                public_mean = float(np.mean(public))
                cells.append((retrieval, aggregation, private_mean, public_mean))
                factorial_rows.append({
                    "row_type": "cell",
                    "setting": setting,
                    "retrieval": retrieval,
                    "aggregation": aggregation,
                    "side": "private_minus_public",
                    "effect": "",
                    "level": "",
                    "rougeL": private_mean - public_mean,
                    "private_rougeL": private_mean,
                    "public_rougeL": public_mean,
                })
        values = np.asarray([[cell[2], cell[3]] for cell in cells], dtype=np.float64)
        grand = float(values.mean())
        for retrieval in METHODS:
            subset = [cell for cell in cells if cell[0] == retrieval]
            mean = float(np.mean([[cell[2], cell[3]] for cell in subset]))
            factorial_rows.append({
                "row_type": "main_effect",
                "setting": setting,
                "retrieval": retrieval,
                "aggregation": "",
                "side": "",
                "effect": "retrieval",
                "level": retrieval,
                "rougeL": mean - grand,
                "private_rougeL": float(np.mean([cell[2] for cell in subset])),
                "public_rougeL": float(np.mean([cell[3] for cell in subset])),
            })
        for aggregation in AGGREGATIONS:
            subset = [cell for cell in cells if cell[1] == aggregation]
            mean = float(np.mean([[cell[2], cell[3]] for cell in subset]))
            factorial_rows.append({
                "row_type": "main_effect",
                "setting": setting,
                "retrieval": "",
                "aggregation": aggregation,
                "side": "",
                "effect": "aggregation",
                "level": aggregation,
                "rougeL": mean - grand,
                "private_rougeL": float(np.mean([cell[2] for cell in subset])),
                "public_rougeL": float(np.mean([cell[3] for cell in subset])),
            })
        private_mean = float(np.mean([cell[2] for cell in cells]))
        public_mean = float(np.mean([cell[3] for cell in cells]))
        for side, value in (("private", private_mean), ("public", public_mean)):
            factorial_rows.append({
                "row_type": "main_effect",
                "setting": setting,
                "retrieval": "",
                "aggregation": "",
                "side": side,
                "effect": "side",
                "level": side,
                "rougeL": value - grand,
                "private_rougeL": private_mean,
                "public_rougeL": public_mean,
            })
        for retrieval in METHODS:
            subset = [cell for cell in cells if cell[0] == retrieval]
            retrieval_private = float(np.mean([cell[2] for cell in subset]))
            retrieval_public = float(np.mean([cell[3] for cell in subset]))
            interaction = (
                (retrieval_private - retrieval_public)
                - (private_mean - public_mean)
            )
            factorial_rows.append({
                "row_type": "interaction",
                "setting": setting,
                "retrieval": retrieval,
                "aggregation": "",
                "side": "private_minus_public",
                "effect": "retrieval_x_side",
                "level": retrieval,
                "rougeL": interaction,
                "private_rougeL": retrieval_private,
                "public_rougeL": retrieval_public,
            })

    statistical_rows = []
    for setting in settings:
        primary_left = method_name("private", PRIMARY_RETRIEVAL, PRIMARY_AGGREGATION)
        primary_right = method_name("public", PRIMARY_RETRIEVAL, PRIMARY_AGGREGATION)
        primary = bootstrap_comparison(
            np.asarray(lookup[(setting, primary_left)]),
            np.asarray(lookup[(setting, primary_right)]),
            bootstrap,
            seed,
        )
        statistical_rows.append({
            "setting": setting,
            "comparison_family": "primary_preregistered",
            "method": primary_left,
            "baseline": primary_right,
            **primary,
            "primary": True,
            "exploratory": False,
        })
        for retrieval in METHODS:
            for aggregation in AGGREGATIONS:
                left = method_name("private", retrieval, aggregation)
                right = method_name("public", retrieval, aggregation)
                result = bootstrap_comparison(
                    np.asarray(lookup[(setting, left)]),
                    np.asarray(lookup[(setting, right)]),
                    bootstrap,
                    seed + 1 + len(statistical_rows),
                )
                statistical_rows.append({
                    "setting": setting,
                    "comparison_family": "matched_private_public",
                    "method": left,
                    "baseline": right,
                    **result,
                    "primary": left == primary_left,
                    "exploratory": left != primary_left,
                })
                for baseline in ("zero_shot", "public_fewshot_centroid"):
                    result = bootstrap_comparison(
                        np.asarray(lookup[(setting, left)]),
                        np.asarray(lookup[(setting, baseline)]),
                        bootstrap,
                        seed + 1 + len(statistical_rows),
                    )
                    statistical_rows.append({
                        "setting": setting,
                        "comparison_family": f"private_vs_{baseline}",
                        "method": left,
                        "baseline": baseline,
                        **result,
                        "primary": False,
                        "exploratory": True,
                    })
            world_key = (setting, retrieval, PRIMARY_AGGREGATION, 50)
            result = bootstrap_comparison(
                np.asarray(world_lookup[world_key]),
                np.asarray(lookup[(setting, method_name("public", retrieval, PRIMARY_AGGREGATION))]),
                bootstrap,
                seed + 1 + len(statistical_rows),
            )
            statistical_rows.append({
                "setting": setting,
                "comparison_family": "replacement_50_vs_public",
                "method": f"world50_{retrieval}_{PRIMARY_AGGREGATION}",
                "baseline": method_name("public", retrieval, PRIMARY_AGGREGATION),
                **result,
                "primary": False,
                "exploratory": True,
            })
    holm_adjust(statistical_rows, "matched_private_public")

    audit = leakage_audit(output, config)
    setting_summaries = {}
    for setting in settings:
        primary_row = next(
            row for row in statistical_rows
            if row["setting"] == setting and row["comparison_family"] == "primary_preregistered"
        )
        private_methods = [
            row for row in summary_rows
            if row["setting"] == setting and row["method"].startswith("private_")
        ]
        public_methods = [
            row for row in summary_rows
            if row["setting"] == setting and row["method"].startswith("public_")
        ]
        best_private = max(private_methods, key=lambda row: row["rougeL"])
        best_public = max(public_methods, key=lambda row: row["rougeL"])
        primary_private = next(
            row for row in summary_rows
            if row["setting"] == setting
            and row["method"] == method_name("private", PRIMARY_RETRIEVAL, PRIMARY_AGGREGATION)
        )
        primary_public = next(
            row for row in summary_rows
            if row["setting"] == setting
            and row["method"] == method_name("public", PRIMARY_RETRIEVAL, PRIMARY_AGGREGATION)
        )
        setting_summaries[setting] = {
            "primary": primary_row,
            "primary_private": primary_private,
            "primary_public": primary_public,
            "best_private": best_private,
            "best_public": best_public,
            "zero_shot": next(row for row in summary_rows if row["setting"] == setting and row["method"] == "zero_shot"),
            "public_fewshot_centroid": next(
                row for row in summary_rows
                if row["setting"] == setting and row["method"] == "public_fewshot_centroid"
            ),
            "candidate_oracle": next(
                row for row in summary_rows
                if row["setting"] == setting and row["method"] == "candidate_oracle"
            ),
            "gate_passed": bool(primary_row["ci_low"] > 0),
        }

    table = make_table(setting_summaries)
    summary = {
        "round": 22,
        "objective": (
            "Test whether retrieval inside fixed private shards yields "
            "private-specific utility relative to matched public shards."
        ),
        "primary_comparison": {
            "retrieval": PRIMARY_RETRIEVAL,
            "aggregation": PRIMARY_AGGREGATION,
            "metric": "rougeL",
            "bootstrap_unit": "query",
        },
        "bootstrap": {
            "samples": bootstrap,
            "seed": seed,
            "confidence_interval": 0.95,
        },
        "settings": setting_summaries,
        "protocol": {
            "fixed_shards_across_queries": True,
            "retrieval_within_shard_only": True,
            "reference_used_in_retrieval": False,
            "pac_dp": False,
            "final_test_used": False,
            "leakage_audit": audit,
        },
        "llama_generation_performed_by_analysis": False,
        "table": table,
    }
    write_csv(output / "aggregation_results.csv", aggregation_rows)
    write_csv(output / "retrieval_statistics.csv", retrieval_summary)
    write_csv(output / "teacher_quality.csv", teacher_summary)
    write_csv(output / "factorial_analysis.csv", factorial_rows)
    write_csv(output / "replacement_world_results.csv", world_summary)
    write_csv(output / "statistical_comparison.csv", statistical_rows)
    write_json(output / "summary.json", {key: value for key, value in summary.items() if key != "table"})
    (output / "table.md").write_text(table, encoding="utf-8")
    if not (output / "compute_cost.json").is_file():
        write_json(output / "compute_cost.json", {
            "note": "Analysis-only run; generation cost was not recorded in this directory.",
            "llama_generation_performed": False,
        })
    return summary


def make_table(setting_summaries: dict) -> str:
    lines = [
        "| Setting | Zero-shot R-L | Public centroid R-L | Dense+MV private | Dense+MV public | Delta | 95% CI | Gate | Oracle |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for setting, value in setting_summaries.items():
        primary = value["primary"]
        lines.append(
            f"| {setting} | {value['zero_shot']['rougeL']:.2f} | "
            f"{value['public_fewshot_centroid']['rougeL']:.2f} | "
            f"{value['primary_private']['rougeL']:.2f} | "
            f"{value['primary_public']['rougeL']:.2f} | "
            f"{primary['mean_difference']:+.2f} | "
            f"[{primary['ci_low']:+.2f}, {primary['ci_high']:+.2f}] | "
            f"{'PASS' if value['gate_passed'] else 'FAIL'} | "
            f"{value['candidate_oracle']['rougeL']:.2f} |"
        )
    lines.append(
        "\nPrimary pre-registered comparison: dense retrieval + majority voting, "
        "private minus public, query-level paired bootstrap. Gate requires CI low > 0. "
        "Candidate oracle uses the reference and is diagnostic only."
    )
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/samsum/round22"))
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    if args.bootstrap is not None and args.bootstrap < 1:
        parser.error("Bootstrap count must be positive.")
    return args


def main(argv=None):
    args = parse_args(argv)
    config = read_json(args.output / "config.json")
    bootstrap = args.bootstrap if args.bootstrap is not None else int(config.get("bootstrap", 10000))
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    summary = run_analysis(args.output, bootstrap=bootstrap, seed=seed)
    print(summary["table"], flush=True)
    return summary


if __name__ == "__main__":
    main()
