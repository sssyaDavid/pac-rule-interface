"""Compare histogram, consensus-gated, and decode-first PAC for KSA."""

import hashlib
import json
from pathlib import Path

import numpy as np

import run_ksa_llama8b_sweep as sweep
from run_ksa_llama8b import teacher_prompt, teacher_votes


def noise_factor(values, budget):
    roots, basis = sweep.pac_geometry(values)
    if not roots.size:
        return basis, 0.0
    variances = roots * roots.sum() / (2 * budget)
    factor = np.sqrt(variances)[:, None] * basis
    bound = float(np.sum(roots**2 / variances) / 2)
    return factor, bound


def evaluate_query(query, row, groups, model, cache, identity, ignored, scorer, args):
    def rng(stream):
        return np.random.default_rng([args.seed, query, stream])

    # Read the teacher responses from the existing 32-query run.
    # A cache miss signals a configuration mismatch before scoring starts.
    answers = []
    for group in groups:
        prompt = teacher_prompt(row["dialogue"], group)
        material = f"{identity}\n{model.max_new_tokens}\n{prompt}"
        key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if key not in cache:
            raise ValueError(f"Query {query}: teacher cache miss. Check the original run settings.")
        answers.append(cache[key])

    vocabulary, votes = teacher_votes(row["dialogue"], answers, ignored)
    histograms, _ = sweep.worlds_and_labels(votes, args, rng(1))
    k = min(args.k, len(vocabulary))
    if k == 0:
        raise ValueError(f"Query {query}: empty public vocabulary")

    clean = np.argsort(-histograms, axis=1, kind="stable")[:, :k]
    clean_sets = np.sort(clean, axis=1)
    distinct, counts = np.unique(clean_sets, axis=0, return_counts=True)
    consensus = len(distinct) == 1

    selection_vectors = np.zeros(histograms.shape, dtype=float)
    np.put_along_axis(selection_vectors, clean, 1.0, axis=1)

    # Same finite prior and utility-world sampling as the previous sweep.
    sampled = rng(2).choice(args.worlds, args.summary_draws, replace=False)
    clean_sample = clean_sets[sampled]

    def private_release(values, budget, random):
        factor, bound = noise_factor(values, budget)
        released = sweep.release(
            values[sampled], k, "pac", budget, random, factor
        )
        return np.sort(released, axis=1), bound

    def score_releases(releases, bound=None):
        summaries = []
        for selected, reference in zip(releases, clean_sample):
            # All arms render the keyword set in the same public order.
            keywords = [vocabulary[i] for i in selected]
            result = sweep.score_summary(row, keywords, model, cache, identity, scorer)
            result["keyword_overlap_with_no_noise"] = (
                len(set(selected.tolist()) & set(reference.tolist())) / k
            )
            summaries.append(result)
        return {"summaries": summaries, "pac_trace_upper_bound_nats": bound}

    methods = {
        "no_keywords": {"summaries": [
            sweep.score_summary(row, None, model, cache, identity, scorer)
        ]},
        "no_noise": score_releases(clean_sample),
    }

    for index, budget in enumerate(args.budgets):
        suffix = f"{budget:g}"
        hist_release, hist_bound = private_release(histograms, budget, rng(100 + index))
        methods[f"histogram_pac_{suffix}"] = score_releases(hist_release, hist_bound)
        methods[f"consensus_then_histogram_{suffix}"] = (
            score_releases(clean_sample, 0.0)
            if consensus else methods[f"histogram_pac_{suffix}"]
        )

        decoded, decoded_bound = private_release(
            selection_vectors, budget, rng(200 + index)
        )
        if consensus and (decoded_bound != 0 or not np.array_equal(decoded, clean_sample)):
            raise AssertionError("A consensus query must preserve its selection at zero budget.")
        methods[f"decode_first_pac_{suffix}"] = score_releases(decoded, decoded_bound)

    return {
        "query": query,
        "reference": row["summary"],
        "consensus": consensus,
        "distinct_no_noise_keyword_sets": len(distinct),
        "modal_keyword_set_fraction": float(counts.max() / args.worlds),
        "methods": methods,
    }


original_summarize = sweep.summarize


def summarize(rows):
    result = {"all_queries": original_summarize(rows)}
    for label, flag in (("consensus_queries", True), ("disputed_queries", False)):
        subset = [row for row in rows if row["consensus"] == flag]
        result[label] = {
            "count": len(subset),
            "methods": original_summarize(subset) if subset else {},
        }
    return result


if __name__ == "__main__":
    sweep.evaluate_query = evaluate_query
    sweep.summarize = summarize
    sweep.main()
