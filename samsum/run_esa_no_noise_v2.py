"""Evaluate whether private teacher embeddings improve public candidate ranking."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from rouge_score import rouge_scorer

import run_esa_no_noise as base
import run_ksa_llama8b_sweep as sweep


METRICS = base.METRICS
METHODS = (
    "direct",
    "random_candidate",
    "public_centroid",
    "esa_no_noise",
    "esa_all_teachers",
    "oracle",
    "ksa_no_noise",
    "ksa_histogram_pac_0.02",
    "ksa_decode_first_pac_0.02",
)


def cached_direct(query, row, old, cache, identity, max_new_tokens):
    """Verify that the reused direct prediction belongs to the public-only prompt."""
    prompt = sweep.summary_prompt(row["dialogue"], None)
    material = f"{identity}\n{max_new_tokens}\n{prompt}"
    key = hashlib.sha256(material.encode("utf-8")).hexdigest()
    cached = cache.get(key)
    reported = old["methods"]["no_keywords"]["summaries"][0]["summary"]

    if cached is None or cached.strip() != reported.strip() or not reported.strip():
        raise ValueError(f"Query {query}: cannot verify the cached public-only summary.")
    return reported.strip()


def checked_worlds(query, cfg, old):
    """Replay the KSA world builder and check the target membership prior."""
    identity_votes = np.eye(cfg.teachers, dtype=np.int64)
    rng = np.random.default_rng([cfg.seed, query, 1])
    masks, labels = sweep.worlds_and_labels(identity_votes, cfg, rng)

    if masks.shape != (cfg.worlds, cfg.teachers):
        raise ValueError(f"Query {query}: unexpected world-mask shape {masks.shape}")
    if not np.isin(masks, [0, 1]).all():
        raise ValueError(f"Query {query}: world masks must be binary")
    if not (masks.sum(axis=1) == cfg.teachers_per_world).all():
        raise ValueError(f"Query {query}: inconsistent teacher counts across worlds")
    if labels.shape != (cfg.worlds,) or not np.array_equal(labels, masks[:, 0] == 1):
        raise ValueError(f"Query {query}: teacher 0 membership does not match the masks")
    if np.count_nonzero(labels) * 2 != cfg.worlds:
        raise ValueError(f"Query {query}: teacher 0 is not balanced")

    stored_masks = old.get("world_masks")
    stored_labels = old.get("member_labels")
    if stored_masks is not None and not np.array_equal(masks, stored_masks):
        raise ValueError(f"Query {query}: masks disagree with stored KSA masks")
    if stored_labels is not None and not np.array_equal(labels, stored_labels):
        raise ValueError(f"Query {query}: labels disagree with stored KSA labels")

    return masks, labels, {
        "matched_stored_masks": stored_masks is not None,
        "matched_stored_member_labels": stored_labels is not None,
        "mask_sha256": hashlib.sha256(
            masks.astype(np.uint8).tobytes()
        ).hexdigest(),
    }


def mean_scores(scores):
    return {
        metric: float(np.mean([entry[metric] for entry in scores]))
        for metric in METRICS
    }


def evaluate(query, row, old, answers, candidates, masks, labels, audit, encoder, scorer, out):
    embeddings = encoder.encode(answers + candidates)
    teacher_vectors = embeddings[:len(answers)]
    candidate_vectors = embeddings[len(answers):]
    world_means = masks @ teacher_vectors / masks.sum(axis=1, keepdims=True)

    # All candidates are normalized, so dot product and cosine give the
    # same ranking for a nonzero query vector. A zero vector ties at index 0.
    selected = (world_means @ candidate_vectors.T).argmax(axis=1)
    public_pick = int(
        (candidate_vectors.mean(axis=0) @ candidate_vectors.T).argmax()
    )
    all_teacher_pick = int(
        (teacher_vectors.mean(axis=0) @ candidate_vectors.T).argmax()
    )

    candidate_scores = [
        {
            metric: score.fmeasure
            for metric, score in scorer.score(row["summary"], text).items()
        }
        for text in candidates
    ]
    oracle = max(range(len(candidates)), key=lambda i: candidate_scores[i]["rougeL"])
    methods = {
        "direct": candidate_scores[0],
        "random_candidate": mean_scores(candidate_scores),
        "public_centroid": candidate_scores[public_pick],
        "esa_no_noise": mean_scores([candidate_scores[i] for i in selected]),
        "esa_all_teachers": candidate_scores[all_teacher_pick],
        "oracle": candidate_scores[oracle],
        "ksa_no_noise": mean_scores(old["methods"]["no_noise"]["summaries"]),
        "ksa_histogram_pac_0.02": mean_scores(
            old["methods"]["histogram_pac_0.02"]["summaries"]
        ),
        "ksa_decode_first_pac_0.02": mean_scores(
            old["methods"]["decode_first_pac_0.02"]["summaries"]
        ),
    }

    np.savez_compressed(
        out / f"query_{query:03d}_embeddings.npz",
        teacher_embeddings=teacher_vectors,
        candidate_embeddings=candidate_vectors,
        world_masks=masks,
        world_means=world_means,
        member_labels=labels,
    )
    return {
        "query": query,
        "reference": row["summary"],
        "candidate_count": len(candidates),
        "candidates": [
            {"text": text, **score} for text, score in zip(candidates, candidate_scores)
        ],
        "public_centroid_candidate_id": public_pick,
        "all_teachers_candidate_id": all_teacher_pick,
        "oracle_candidate_id": oracle,
        "esa_selected_candidate_ids": selected.tolist(),
        "esa_distinct_selections": int(np.unique(selected).size),
        "teacher_inclusion_priors": masks.mean(axis=0).tolist(),
        "world_audit": audit,
        "methods": methods,
    }


def aggregate(rows, seed):
    means = {
        name: mean_scores([row["methods"][name] for row in rows])
        for name in METHODS
    }
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(rows), size=(10000, len(rows)))
    deltas = {}
    for a, b in (
        ("esa_no_noise", "public_centroid"),
        ("esa_no_noise", "random_candidate"),
        ("esa_no_noise", "direct"),
        ("esa_all_teachers", "esa_no_noise"),
        ("oracle", "direct"),
        ("oracle", "esa_no_noise"),
    ):
        by_metric = {}
        for metric in METRICS:
            diff = 100 * np.array([
                row["methods"][a][metric] - row["methods"][b][metric]
                for row in rows
            ])
            by_metric[metric] = {
                "mean_delta_points": float(diff.mean()),
                "paired_bootstrap_95_ci_points": np.quantile(
                    diff[samples].mean(axis=1), [0.025, 0.975]
                ).tolist(),
                "wins": int(np.sum(diff > 1e-10)),
                "ties": int(np.sum(np.abs(diff) <= 1e-10)),
                "losses": int(np.sum(diff < -1e-10)),
            }
        deltas[f"{a}_minus_{b}"] = by_metric

    return {
        "methods": means,
        "paired_deltas": deltas,
        "unanimous_esa_queries": sum(
            row["esa_distinct_selections"] == 1 for row in rows
        ),
        "mean_candidate_count": float(np.mean([row["candidate_count"] for row in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reuse-candidates")
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--encoder-device", default="cpu")
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--limit", type=int, default=32)
    args = parser.parse_args()
    if min(args.candidates, args.limit) < 1:
        parser.error("--candidates and --limit must be positive")

    previous = base.load_json(args.previous)
    if len(previous["rows"]) < args.limit:
        parser.error("The KSA report has fewer queries than requested.")
    cfg = argparse.Namespace(**previous["configuration"])
    train, test = base.read_jsonl(cfg.train), base.read_jsonl(cfg.test)
    groups = sweep.teacher_groups(train, test, cfg)
    cache = base.load_json(cfg.cache)
    identity = str(Path(cfg.model).resolve())

    # Verify the prior, public prompt and teacher cache before loading models.
    inputs = []
    for old in previous["rows"][:args.limit]:
        query = old["query"]
        row = test[query]
        if row["summary"] != old["reference"]:
            raise ValueError(f"Query {query}: reference mismatch")
        direct = cached_direct(query, row, old, cache, identity, cfg.max_new_tokens)
        answers = base.teacher_answers(row, groups, cache, identity, cfg.max_new_tokens)
        if any(not answer.strip() for answer in answers):
            raise ValueError(f"Query {query}: empty teacher summary")
        masks, labels, audit = checked_worlds(query, cfg, old)
        inputs.append((query, row, old, direct, answers, masks, labels, audit))

    world_builder_sha256 = hashlib.sha256(
        inspect.getsource(sweep.worlds_and_labels).encode("utf-8")
    ).hexdigest()
    print(
        f"Verified {len(inputs)} public prompts and reconstructed world lists. "
        f"Stored KSA masks available for {sum(i[-1]['matched_stored_masks'] for i in inputs)} queries.",
        flush=True,
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candidate_cache_path = out / "public_candidates.json"
    public_cache = {}
    if args.reuse_candidates and Path(args.reuse_candidates).is_file():
        public_cache.update(base.load_json(args.reuse_candidates))
    if candidate_cache_path.is_file():
        public_cache.update(base.load_json(candidate_cache_path))

    encoder = base.Encoder(args.encoder, args.encoder_device)
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    device = getattr(cfg, "device", None) or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    lm = None
    rows = []
    for query, row, old, direct, answers, masks, labels, audit in inputs:
        seed = cfg.seed + 10000 + query
        material = json.dumps([
            identity, base.candidate_prompt(row["dialogue"]), direct,
            cfg.max_new_tokens, args.candidates, seed, base.TEMPERATURE, base.TOP_P,
        ], ensure_ascii=False)
        key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if key not in public_cache:
            if lm is None:
                print(f"Loading Llama on {device}", flush=True)
                lm = base.LocalSummarizer(identity, device, cfg.max_new_tokens)
            public_cache[key] = base.sample_candidates(
                lm, row["dialogue"], direct, args.candidates, seed
            )
        base.save_json(candidate_cache_path, public_cache)

        rows.append(evaluate(
            query, row, old, answers, public_cache[key],
            masks, labels, audit, encoder, scorer, out,
        ))
        base.save_json(out / "results.json", {
            "completed_queries": len(rows),
            "previous_ksa_report": args.previous,
            "encoder": args.encoder,
            "world_builder_sha256": world_builder_sha256,
            "worlds_per_query": cfg.worlds,
            "teachers_per_world": cfg.teachers_per_world,
            "target_teacher": 0,
            "requested_sampled_candidates_per_query": args.candidates,
            "summary": aggregate(rows, cfg.seed),
            "rows": rows,
        })
        print(
            f"Finished {len(rows)}/{args.limit} | query={query} "
            f"| candidates={rows[-1]['candidate_count']} "
            f"| ESA choices={rows[-1]['esa_distinct_selections']}",
            flush=True,
        )

    print(json.dumps(aggregate(rows, cfg.seed), indent=2), flush=True)
    print(f"Saved to {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
