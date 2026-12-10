"""Tune public-anchored ESA on cached data and evaluate on held-out dialogues."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from rouge_score import rouge_scorer

import run_esa_no_noise as base
import run_ksa_llama8b_sweep as sweep
from run_ksa_llama8b import generate_cached
from run_esa_pac_cached import calibrate, release_scores


METRICS = base.METRICS
METHODS = (
    "public_centroid",
    "original_decode_first_pac",
    "anchored_no_noise",
    "anchored_decode_first_pac",
)


def normalize(vector):
    """Normalize rows or one vector, leaving zero vectors at zero."""
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, norm, out=np.zeros_like(vector), where=norm > 0)


def release_ids(clean, candidates, budget, draws, seed):
    one_hot = np.eye(candidates, dtype=np.float64)[clean]
    factor, bound = calibrate(one_hot, budget)
    sampled = release_scores(
        one_hot, factor, draws, np.random.default_rng(seed)
    )
    if np.unique(clean).size == 1:
        if bound != 0.0 or not np.all(sampled == clean[0]):
            raise AssertionError("A consensus decision must be released unchanged.")
    return sampled, bound


def candidate_score_matrix(scorer, reference, candidates):
    rows = []
    for candidate in candidates:
        score = scorer.score(reference, candidate)
        rows.append([score[metric].fmeasure for metric in METRICS])
    return np.asarray(rows, dtype=np.float64)


def summarize_ids(ids, scores):
    values = scores[ids].reshape(-1, len(METRICS)).mean(axis=0)
    return dict(zip(METRICS, map(float, values)))


def ranking_signals(world_means, candidates):
    # Use cosine scores on both sides so alpha combines comparable quantities.
    # Normalizing a nonzero world mean preserves the original ESA ordering.
    public = normalize(candidates.mean(axis=0)) @ candidates.T
    original = world_means @ candidates.T
    private = normalize(world_means) @ candidates.T
    return public, original, private


def tuned_alpha(dev_dir, dev, args):
    deltas = {alpha: [] for alpha in args.alphas}
    for row in dev["rows"]:
        query = row["query"]
        with np.load(
            dev_dir / f"query_{query:03d}_embeddings.npz", allow_pickle=False
        ) as archive:
            means = archive["world_means"].astype(np.float64)
            candidates = archive["candidate_embeddings"].astype(np.float64)

        public, original, private = ranking_signals(means, candidates)
        original_ids = original.argmax(axis=1)
        if not np.array_equal(original_ids, row["esa_selected_candidate_ids"]):
            raise ValueError(f"Development query {query}: cached ranking mismatch.")
        if np.unique(original_ids).size == 1:
            continue

        scores = np.array([candidate["rougeL"] for candidate in row["candidates"]])
        public_score = scores[int(public.argmax())]
        for alpha in args.alphas:
            clean = ((1 - alpha) * public + alpha * private).argmax(axis=1)
            ids, _ = release_ids(
                clean, len(candidates), args.budget, args.draws,
                [args.seed, query, 100],
            )
            deltas[alpha].append(float(scores[ids].mean() - public_score))

    if not next(iter(deltas.values())):
        raise ValueError("No disputed queries in the development set.")
    means = {alpha: float(np.mean(values)) for alpha, values in deltas.items()}
    # Smaller alpha wins an exact tie. The holdout is never used here.
    best = max(means, key=lambda alpha: (means[alpha], -alpha))
    return best, {
        "disputed_queries": len(deltas[best]),
        "mean_rougeL_delta_points_by_alpha": {
            f"{alpha:g}": 100 * value for alpha, value in means.items()
        },
    }


def evaluate_query(query, row, candidates, answers, encoder, scorer, cfg, alpha, args, out):
    vectors = encoder.encode(answers + candidates)
    teacher_vectors = vectors[:len(answers)]
    candidate_vectors = vectors[len(answers):]

    masks, labels = sweep.worlds_and_labels(
        np.eye(len(answers), dtype=np.int64),
        cfg,
        np.random.default_rng([cfg.seed, query, 1]),
    )
    if (
        masks.shape != (cfg.worlds, cfg.teachers)
        or not np.isin(masks, [0, 1]).all()
        or not (masks.sum(axis=1) == cfg.teachers_per_world).all()
        or not np.array_equal(labels, masks[:, 0] == 1)
        or np.count_nonzero(labels) * 2 != cfg.worlds
    ):
        raise ValueError(f"Holdout query {query}: invalid finite world prior.")

    means = masks @ teacher_vectors / masks.sum(axis=1, keepdims=True)
    public, original, private = ranking_signals(means, candidate_vectors)
    public_id = int(public.argmax())
    original_ids = original.argmax(axis=1)
    anchored_ids = ((1 - alpha) * public + alpha * private).argmax(axis=1)

    original_pac, original_bound = release_ids(
        original_ids, len(candidates), args.budget, args.draws,
        [args.seed, query, 200],
    )
    anchored_pac, anchored_bound = release_ids(
        anchored_ids, len(candidates), args.budget, args.draws,
        [args.seed, query, 200],
    )
    scores = candidate_score_matrix(scorer, row["summary"], candidates)
    np.savez_compressed(
        out / f"query_{query:03d}_embeddings.npz",
        candidate_embeddings=candidate_vectors,
        teacher_embeddings=teacher_vectors,
        world_means=means,
        world_masks=masks,
        member_labels=labels,
    )

    return {
        "query": query,
        "reference": row["summary"],
        "original_disputed": bool(np.unique(original_ids).size > 1),
        "anchored_distinct_choices": int(np.unique(anchored_ids).size),
        "public_candidate_id": public_id,
        "original_no_noise_ids": original_ids.tolist(),
        "anchored_no_noise_ids": anchored_ids.tolist(),
        "candidates": [
            {"text": text, **summarize_ids(np.array([i]), scores)}
            for i, text in enumerate(candidates)
        ],
        "methods": {
            "public_centroid": summarize_ids(np.array([public_id]), scores),
            "original_decode_first_pac": {
                **summarize_ids(original_pac, scores),
                "trace_upper_bound_nats": original_bound,
            },
            "anchored_no_noise": summarize_ids(anchored_ids, scores),
            "anchored_decode_first_pac": {
                **summarize_ids(anchored_pac, scores),
                "trace_upper_bound_nats": anchored_bound,
            },
        },
    }


def aggregate(rows, seed):
    if not rows:
        return {"queries": 0}

    means = {
        name: {
            metric: float(np.mean([row["methods"][name][metric] for row in rows]))
            for metric in METRICS
        }
        for name in METHODS
    }
    bootstrap = np.random.default_rng(seed).integers(
        len(rows), size=(10000, len(rows))
    )
    pairs = (
        ("anchored_decode_first_pac", "public_centroid"),
        ("anchored_no_noise", "public_centroid"),
        ("original_decode_first_pac", "public_centroid"),
        ("anchored_decode_first_pac", "original_decode_first_pac"),
        ("anchored_decode_first_pac", "anchored_no_noise"),
    )
    deltas = {}
    for left, right in pairs:
        diff = 100 * np.array([
            row["methods"][left]["rougeL"] - row["methods"][right]["rougeL"]
            for row in rows
        ])
        deltas[f"{left}_minus_{right}"] = {
            "mean_delta_points": float(diff.mean()),
            "paired_bootstrap_95_ci_points": np.quantile(
                diff[bootstrap].mean(axis=1), [0.025, 0.975]
            ).tolist(),
            "wins": int(np.sum(diff > 1e-10)),
            "ties": int(np.sum(np.abs(diff) <= 1e-10)),
            "losses": int(np.sum(diff < -1e-10)),
        }
    return {"queries": len(rows), "methods": means, "paired_rougeL": deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--start", type=int, default=32)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--budget", type=float, default=0.02)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder-device", default="cpu")
    args = parser.parse_args()
    if args.start < 0 or min(args.limit, args.candidates, args.draws) < 1:
        parser.error("Check the holdout range and sample counts.")
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("--budget must be positive and finite.")
    if any(not 0 < alpha <= 1 for alpha in args.alphas):
        parser.error("Alpha values must be in (0, 1].")

    dev = base.load_json(args.dev_dir / "results.json")
    previous = base.load_json(dev["previous_ksa_report"])
    cfg = argparse.Namespace(**previous["configuration"])
    train, test = base.read_jsonl(cfg.train), base.read_jsonl(cfg.test)
    groups = sweep.teacher_groups(train, test, cfg)
    stop = args.start + args.limit
    if stop > len(test):
        parser.error(f"Only {len(test)} test rows are available.")
    dev_queries = {row["query"] for row in dev["rows"]}
    dev_dialogues = {" ".join(test[q]["dialogue"].split()) for q in dev_queries}
    if any(
        q in dev_queries or " ".join(test[q]["dialogue"].split()) in dev_dialogues
        for q in range(args.start, stop)
    ):
        parser.error("The requested holdout overlaps the development dialogues.")

    if args.candidates != dev["requested_sampled_candidates_per_query"]:
        parser.error("Use the same requested candidate count as the development run.")
    alpha, tuning = tuned_alpha(args.dev_dir, dev, args)
    print(f"Frozen alpha={alpha:g}, budget={args.budget:g}", flush=True)
    print(json.dumps(tuning, indent=2), flush=True)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "internal_generations.json"
    public_cache_path = out / "public_candidates.json"
    cache = base.load_json(cache_path) if cache_path.exists() else {}
    public_cache = base.load_json(public_cache_path) if public_cache_path.exists() else {}

    identity = str(Path(cfg.model).resolve())
    device = getattr(cfg, "device", None) or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    encoder = base.Encoder(dev["encoder"], args.encoder_device)
    lm = base.LocalSummarizer(identity, device, cfg.max_new_tokens)
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)

    rows = []
    for query in range(args.start, stop):
        row = test[query]
        direct = generate_cached(
            cache, lm, identity, sweep.summary_prompt(row["dialogue"], None)
        ).strip()
        answers = [
            generate_cached(
                cache, lm, identity, base.teacher_prompt(row["dialogue"], group)
            )
            for group in groups
        ]
        if not direct or any(not answer.strip() for answer in answers):
            raise ValueError(f"Query {query}: Llama produced an empty summary.")
        base.save_json(cache_path, cache)

        seed = cfg.seed + 10000 + query
        material = json.dumps([
            identity, base.candidate_prompt(row["dialogue"]), direct,
            cfg.max_new_tokens, args.candidates, seed, base.TEMPERATURE, base.TOP_P,
        ], ensure_ascii=False)
        key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if key not in public_cache:
            public_cache[key] = base.sample_candidates(
                lm, row["dialogue"], direct, args.candidates, seed
            )
            base.save_json(public_cache_path, public_cache)

        rows.append(evaluate_query(
            query, row, public_cache[key], answers, encoder, scorer,
            cfg, alpha, args, out,
        ))
        disputed = [row for row in rows if row["original_disputed"]]
        summary = {
            "all": aggregate(rows, args.seed),
            "original_disputed": aggregate(disputed, args.seed),
        }
        base.save_json(out / "results.json", {
            "configuration": {**vars(args), "dev_dir": str(args.dev_dir), "out_dir": str(out)},
            "frozen_alpha": alpha,
            "development_tuning": tuning,
            "completed_queries": len(rows),
            "summary": summary,
            "rows": rows,
        })
        print(
            f"Finished {len(rows)}/{args.limit} | query={query} "
            f"| disputed so far={len(disputed)}",
            flush=True,
        )

    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved to {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
