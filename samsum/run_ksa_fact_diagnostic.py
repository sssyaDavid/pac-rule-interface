"""Compare dialogue-only, clean keyword, and reference-guided quote hints."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from rouge_score import rouge_scorer

from run_ksa_llama8b import LocalSummarizer, generate_cached, read_jsonl, write_json
from run_ksa_llama8b_sweep import score_summary


METRICS = ("rouge1", "rouge2", "rougeL")
MODES = ("no_keywords", "clean_keywords", "fact_quotes")


def choose_quotes(dialogue, reference, scorer, max_quotes):
    """Select verbatim dialogue turns using the reference only for selection."""
    turns = [line.strip() for line in dialogue.splitlines() if line.strip()]
    if len(turns) <= 1:
        turns = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", dialogue)
            if part.strip()
        ]
    if not turns:
        raise ValueError("Empty dialogue")

    selected = []
    best_score = 0.0
    while len(selected) < min(max_quotes, len(turns)):
        winner = None
        winning_score = best_score
        for index in range(len(turns)):
            if index in selected:
                continue
            trial = sorted([*selected, index])
            joined = " ".join(turns[i] for i in trial)
            score = scorer.score(reference, joined)["rougeL"].fmeasure
            if score > winning_score:
                winner, winning_score = index, score
        if winner is None:
            break
        selected.append(winner)
        best_score = winning_score

    # Keep the same fallback across queries with no reference overlap.
    if not selected:
        selected = [0]
    return [turns[i] for i in sorted(selected)]


def mean_by_query(row, mode, metric):
    return float(np.mean([sample[metric] for sample in row["methods"][mode]]))


def report(rows, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(rows), size=(10000, len(rows)))
    result = {"methods": {}, "paired_deltas": {}}
    for mode in MODES:
        result["methods"][mode] = {
            metric: float(np.mean([
                mean_by_query(row, mode, metric) for row in rows
            ]))
            for metric in METRICS
        }

    for a, b in (
        ("clean_keywords", "no_keywords"),
        ("fact_quotes", "no_keywords"),
        ("fact_quotes", "clean_keywords"),
    ):
        comparison = {}
        for metric in METRICS:
            delta = 100 * np.array([
                mean_by_query(row, a, metric) - mean_by_query(row, b, metric)
                for row in rows
            ])
            draws = delta[indices].mean(axis=1)
            comparison[metric] = {
                "mean_delta_points": float(delta.mean()),
                "paired_bootstrap_95_ci_points": np.quantile(
                    draws, [0.025, 0.975]
                ).tolist(),
            }
        result["paired_deltas"][f"{a}_minus_{b}"] = comparison
    return result


def write_audit(rows, output_dir, seed):
    rng = np.random.default_rng(seed)
    examples = []
    for row in rows:
        # Select one keyword release per query for manual review, without
        # looking at scores. ROUGE still uses all cached keyword releases.
        keyword_samples = row["methods"]["clean_keywords"]
        sample_id = int(rng.integers(len(keyword_samples)))
        for mode in MODES:
            sample = row["methods"][mode][sample_id if mode == "clean_keywords" else 0]
            examples.append((row, mode, sample["summary"]))

    audit_key = {}
    with (output_dir / "fact_audit_blind.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "audit_id", "query", "dialogue", "reference", "generated_summary",
            "core_actor_correct", "core_action_correct", "core_outcome_correct",
            "unsupported_claim", "notes",
        ])
        for audit_id, index in enumerate(rng.permutation(len(examples)), 1):
            row, mode, prediction = examples[int(index)]
            writer.writerow([
                audit_id, row["query"], row["dialogue"], row["reference"],
                prediction, "", "", "", "", "",
            ])
            audit_key[str(audit_id)] = {"query": row["query"], "method": mode}
    write_json(output_dir / "fact_audit_key.json", audit_key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", default="outputs/ksa_llama8b/decode_first32.json")
    parser.add_argument("--out-dir", default="outputs/ksa_llama8b/fact_diagnostic")
    parser.add_argument("--max-quotes", type=int, default=3)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.max_quotes < 1:
        parser.error("--max-quotes must be positive")

    previous = json.loads(Path(args.previous).read_text(encoding="utf-8"))
    if previous["completed_queries"] != 32 or len(previous["rows"]) != 32:
        parser.error("Expected the completed 32-query decode-first result.")

    cfg = previous["configuration"]
    test = read_jsonl(cfg["test"])
    for row in previous["rows"]:
        if test[row["query"]]["summary"] != row["reference"]:
            raise ValueError(f"Test data mismatch at query {row['query']}")

    identity = str(Path(cfg["model"]).resolve())
    device = args.device or cfg.get("device") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "quote_generations.json"
    cache = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    model = LocalSummarizer(identity, device, cfg["max_new_tokens"])

    rows = []
    for old in previous["rows"]:
        query = old["query"]
        row = test[query]
        quotes = choose_quotes(row["dialogue"], row["summary"], scorer, args.max_quotes)
        # Reuse the exact prompt builder used by the cached groups. This
        # places the quotes in the same "Keyword suggestions" slot.
        fact_summary = score_summary(row, quotes, model, cache, identity, scorer)
        rows.append({
            "query": query,
            "dialogue": row["dialogue"],
            "reference": row["summary"],
            "source_quotes": quotes,
            "methods": {
                "no_keywords": old["methods"]["no_keywords"]["summaries"],
                "clean_keywords": old["methods"]["no_noise"]["summaries"],
                "fact_quotes": [fact_summary],
            },
        })
        write_json(cache_path, cache)
        write_json(out / "results.json", {
            "completed_queries": len(rows),
            "baseline_source": args.previous,
            "max_quotes": args.max_quotes,
            "summary": report(rows, cfg["seed"]),
            "rows": rows,
        })
        print(f"Finished query {len(rows)}/32", flush=True)

    write_audit(rows, out, cfg["seed"])
    print(json.dumps(report(rows, cfg["seed"]), indent=2), flush=True)
    print(f"Saved results and audit files to {out}", flush=True)


if __name__ == "__main__":
    main()
