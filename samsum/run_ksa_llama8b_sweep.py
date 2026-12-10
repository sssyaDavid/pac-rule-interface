"""Sweep DP-JEM and Gaussian PAC on matched SAMSum keyword releases."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from nltk.corpus import stopwords
from rouge_score import rouge_scorer

from run_ksa_llama8b import (
    LocalSummarizer,
    generate_cached,
    jem_topk,
    read_jsonl,
    teacher_prompt,
    teacher_votes,
    write_json,
)


ROUGE = ("rouge1", "rouge2", "rougeL")


def teacher_groups(train, test, args):
    test_dialogues = {row["dialogue"] for row in test}
    pool = list({
        row["dialogue"]: row
        for row in train
        if row["dialogue"] not in test_dialogues
    }.values())
    size = args.teachers * args.shots
    if len(pool) < size:
        raise ValueError(f"Need {size} unique training dialogues outside the test split.")
    ids = np.random.default_rng(args.seed).choice(len(pool), size, replace=False)
    return [[pool[i] for i in group] for group in ids.reshape(args.teachers, args.shots)]


def worlds_and_labels(votes, args, rng):
    """Balance inclusion of teacher 0 while keeping each world the same size."""
    member = np.arange(args.worlds) % 2 == 0
    others = np.arange(1, len(votes))
    histograms = []
    for present in member:
        ids = rng.choice(
            others, args.teachers_per_world - int(present), replace=False
        )
        counts = votes[ids].sum(axis=0)
        if present:
            counts += votes[0]
        histograms.append(counts)
    return np.stack(histograms), member


def pac_geometry(histograms):
    centered = histograms.astype(float)
    centered -= centered.mean(axis=0)
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    tolerance = np.finfo(float).eps * max(centered.shape) * singular[0]
    active = singular > tolerance
    return singular[active] / math.sqrt(len(histograms)), basis[active]


def release(counts, k, mode, parameter, rng, factor=None):
    if mode == "dp":
        return np.stack([jem_topk(row, k, parameter, rng) for row in counts])
    if mode == "pac" and factor.shape[0]:
        samples = rng.standard_normal((len(counts), len(factor)))
        counts = counts + samples @ factor
    return np.argsort(-counts, axis=1, kind="stable")[:, :k]


def deterministic_attack(keywords, labels):
    # Exact optimal lookup attack on this finite deterministic channel.
    cells = {}
    for selection, member in zip(keywords, labels):
        counts = cells.setdefault(tuple(selection.tolist()), [0, 0])
        counts[int(member)] += 1
    return sum(max(counts) for counts in cells.values()) / len(labels)


def empirical_attack(fit, test, labels, vocabulary_size):
    # Estimate per-position word likelihoods on fit releases only.
    k = fit.shape[1]
    positions = np.arange(k)[None, :]
    log_likelihood = []
    for member in (False, True):
        counts = np.ones((k, vocabulary_size), dtype=float)
        subset = fit[labels == member]
        np.add.at(counts, (np.broadcast_to(positions, subset.shape), subset), 1)
        probabilities = counts / counts.sum(axis=1, keepdims=True)
        log_likelihood.append(np.log(probabilities)[positions, test].sum(axis=1))
    margin = log_likelihood[1] - log_likelihood[0]
    return float(np.mean(np.where(np.isclose(margin, 0), 0.5, (margin > 0) == labels)))


def summary_prompt(dialogue, keywords):
    hints = "" if keywords is None else f"\nKeyword suggestions: [{', '.join(keywords)}]\n"
    return (
        f"Dialogue:\n{dialogue}\n{hints}\n"
        "Write a concise factual summary in one or two sentences. "
        "Return only the summary, without a heading, keyword list, or word frequencies."
    )


def score_summary(row, keywords, model, cache, identity, scorer):
    prediction = generate_cached(
        cache, model, identity, summary_prompt(row["dialogue"], keywords)
    )
    scores = scorer.score(row["summary"], prediction)
    return {
        "summary": prediction,
        "keywords": keywords,
        **{metric: scores[metric].fmeasure for metric in ROUGE},
    }


def evaluate_query(query, row, groups, model, cache, identity, ignored, scorer, args):
    def rng(stream):
        return np.random.default_rng([args.seed, query, stream])

    teacher_answers = [
        generate_cached(cache, model, identity, teacher_prompt(row["dialogue"], group))
        for group in groups
    ]
    vocabulary, votes = teacher_votes(row["dialogue"], teacher_answers, ignored)
    histograms, member = worlds_and_labels(votes, args, rng(1))
    roots, basis = pac_geometry(histograms)
    k = min(args.k, len(vocabulary))

    utility_ids = rng(2).choice(args.worlds, args.summary_draws, replace=False)
    utility_counts = histograms[utility_ids]
    attack_counts = np.repeat(histograms, args.attack_draws, axis=0)
    attack_labels = np.repeat(member, args.attack_draws)
    clean_all = release(histograms, k, "plain", None, rng(3))
    clean = clean_all[utility_ids]

    # These are already-generated direct 4-shot answers. Score them without
    # calling the model again. This baseline uses all candidate teachers.
    direct_scores = [scorer.score(row["summary"], answer) for answer in teacher_answers]
    direct_mean = {
        metric: float(np.mean([score[metric].fmeasure for score in direct_scores]))
        for metric in ROUGE
    }
    methods = {
        "no_keywords": {
            "summaries": [score_summary(row, None, model, cache, identity, scorer)],
            "attack_accuracy": 0.5,
        },
        "direct_4shot": {"summaries": [direct_mean]},
    }

    settings = (
        [("plain", None)]
        + [("dp", value) for value in args.eps]
        + [("pac", value) for value in args.budgets]
    )

    for setting, (mode, parameter) in enumerate(settings):
        name = "no_noise" if mode == "plain" else f"{mode}_{parameter:g}"
        factor = bound = None
        if mode == "pac":
            variances = roots * roots.sum() / (2 * parameter)
            factor = np.sqrt(variances)[:, None] * basis
            bound = float(np.sum(roots**2 / variances) / 2) if roots.size else 0.0

        if mode == "plain":
            accuracy = deterministic_attack(clean_all, member)
            selected = clean
        else:
            stream = 10 + 3 * setting
            fit = release(attack_counts, k, mode, parameter, rng(stream), factor)
            test = release(attack_counts, k, mode, parameter, rng(stream + 1), factor)
            accuracy = empirical_attack(fit, test, attack_labels, len(vocabulary))
            selected = release(utility_counts, k, mode, parameter, rng(stream + 2), factor)

        summaries = []
        for sample, ids in enumerate(selected):
            words = [vocabulary[i] for i in ids]
            result = score_summary(row, words, model, cache, identity, scorer)
            result["keyword_overlap_with_no_noise"] = (
                len(set(ids.tolist()) & set(clean[sample].tolist())) / k
            )
            summaries.append(result)
        methods[name] = {
            "summaries": summaries,
            "attack_accuracy": accuracy,
            "pac_trace_upper_bound_nats": bound,
        }

    return {
        "query": query,
        "reference": row["summary"],
        "vocabulary_size": len(vocabulary),
        "pac_covariance_rank": len(roots),
        "methods": methods,
    }


def summarize(rows):
    summary = {}
    for name in rows[0]["methods"]:
        entries = [row["methods"][name] for row in rows]
        result = {}
        keys = ROUGE
        if "keyword_overlap_with_no_noise" in entries[0]["summaries"][0]:
            keys += ("keyword_overlap_with_no_noise",)
        for key in keys:
            query_scores = [
                np.mean([sample[key] for sample in entry["summaries"]])
                for entry in entries
            ]
            result[key] = float(np.mean(query_scores))
        if "attack_accuracy" in entries[0]:
            attacks = [entry["attack_accuracy"] for entry in entries]
            result["mean_member_attack"] = float(np.mean(attacks))
            result["max_observed_query_attack"] = max(attacks)
        if name.startswith("pac_"):
            result["max_per_query_pac_trace_upper_bound_nats"] = max(
                entry["pac_trace_upper_bound_nats"] for entry in entries
            )
        summary[name] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("model", "train", "test", "cache", "out"):
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--device")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--teachers", type=int, default=16)
    parser.add_argument("--shots", type=int, default=4)
    parser.add_argument("--teachers-per-world", type=int, default=12)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--summary-draws", type=int, default=3)
    parser.add_argument("--attack-draws", type=int, default=32)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--eps", type=float, nargs="+", default=[0.5, 1.65, 4.0])
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.005, 0.02, 0.1])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if (
        args.worlds < 2 or args.worlds % 2
        or not 0 < args.teachers_per_world < args.teachers
        or not 1 <= args.summary_draws <= args.worlds
        or min(args.limit, args.shots, args.attack_draws, args.k, args.max_new_tokens) < 1
    ):
        parser.error("Check the world, ensemble, and sample sizes.")
    if any(not math.isfinite(x) or x <= 0 for x in args.eps + args.budgets):
        parser.error("Privacy parameters must be positive and finite.")

    train, test = read_jsonl(args.train), read_jsonl(args.test)
    if len(test) < args.limit:
        parser.error(f"Only {len(test)} test rows available for --limit {args.limit}.")
    groups = teacher_groups(train, test, args)
    identity = str(Path(args.model).resolve())
    cache_path = Path(args.cache)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    ignored = set(stopwords.words("english"))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {identity} on {device}", flush=True)
    model = LocalSummarizer(identity, device, args.max_new_tokens)
    scorer = rouge_scorer.RougeScorer(list(ROUGE), use_stemmer=True)

    rows = []
    for query, row in enumerate(test[:args.limit]):
        print(f"Starting query {query + 1}/{args.limit}", flush=True)
        rows.append(evaluate_query(
            query, row, groups, model, cache, identity, ignored, scorer, args
        ))
        write_json(cache_path, cache)
        write_json(args.out, {
            "configuration": vars(args),
            "completed_queries": len(rows),
            "membership_event": "teacher 0 is selected, conditional on the candidate pool",
            "attack_observation": "ordered released keywords",
            "summary": summarize(rows),
            "rows": rows,
        })
        print(f"Finished query {len(rows)}/{args.limit}", flush=True)

    print(json.dumps(summarize(rows), indent=2), flush=True)
    print(f"Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
