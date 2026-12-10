"""Compare embedding-space and decode-first PAC on cached ESA candidates."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


METRICS = ("rouge1", "rouge2", "rougeL")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def calibrate(values, budget):
    """Return a noise factor on the empirical covariance's support."""
    centered = values.astype(np.float64) - values.mean(axis=0)
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    tolerance = np.finfo(float).eps * max(centered.shape) * singular[0]
    active = singular > tolerance
    roots = singular[active] / math.sqrt(len(values))

    if not roots.size:
        return basis[active], 0.0

    noise_variances = roots * roots.sum() / (2 * budget)
    factor = np.sqrt(noise_variances)[:, None] * basis[active]
    bound = float(0.5 * np.sum(roots**2 / noise_variances))
    if bound > budget + 1e-10:
        raise ValueError(f"Trace bound {bound} exceeds budget {budget}.")
    return factor, bound


def release_scores(scores, score_noise_factor, draws, rng):
    """Sample one release per draw and world, then decode by argmax."""
    worlds = len(scores)
    if not len(score_noise_factor):
        return np.repeat(scores.argmax(axis=1)[:, None], draws, axis=1)

    selected = np.empty((worlds, draws), dtype=np.int64)
    for start in range(0, draws, 128):
        end = min(start + 128, draws)
        standard = rng.standard_normal((worlds, end - start, len(score_noise_factor)))
        noisy = scores[:, None, :] + standard @ score_noise_factor
        selected[:, start:end] = noisy.argmax(axis=-1)
    return selected


def member_attack(fit, test, member, candidates):
    """Fit a candidate-ID lookup attack and score it on independent releases."""
    counts_in = np.bincount(fit[member].ravel(), minlength=candidates)
    counts_out = np.bincount(fit[~member].ravel(), minlength=candidates)
    prediction = np.sign(counts_in - counts_out)
    labels = np.where(member, 1, -1)[:, None]
    guesses = prediction[test]
    correct = np.where(guesses == 0, 0.5, guesses == labels)
    return float(correct.mean())


def score_releases(selected, clean, candidate_metrics, oracle, attack, bound, rank):
    return {
        **{
            metric: float(candidate_metrics[metric][selected].mean())
            for metric in METRICS
        },
        "selection_flip_rate": float(np.mean(selected != clean[:, None])),
        "oracle_selection_rate": float(np.mean(selected == oracle)),
        "teacher0_attack_accuracy": attack,
        "trace_upper_bound_nats": bound,
        "noise_rank": rank,
    }


def checked_embeddings(root, row):
    query = row["query"]
    path = root / f"query_{query:03d}_embeddings.npz"
    with np.load(path, allow_pickle=False) as archive:
        means = archive["world_means"].astype(np.float64)
        candidates = archive["candidate_embeddings"].astype(np.float64)
        member = archive["member_labels"].astype(bool)
        masks = archive["world_masks"]

    if means.ndim != 2 or candidates.ndim != 2 or means.shape[1] != candidates.shape[1]:
        raise ValueError(f"Query {query}: inconsistent embedding dimensions.")
    if len(candidates) != len(row["candidates"]) or not len(candidates):
        raise ValueError(f"Query {query}: candidate embedding count does not match report.")
    if not np.isfinite(means).all() or not np.isfinite(candidates).all():
        raise ValueError(f"Query {query}: non-finite embeddings.")
    if not np.allclose(np.linalg.norm(candidates, axis=1), 1.0, atol=1e-5):
        raise ValueError(f"Query {query}: expected unit-normalized candidate embeddings.")
    if (
        member.shape != (len(means),)
        or masks.shape[0] != len(means)
        or not np.array_equal(member, masks[:, 0] == 1)
        or np.count_nonzero(member) * 2 != len(member)
    ):
        raise ValueError(f"Query {query}: inconsistent or unbalanced teacher 0 labels.")
    return means, candidates, member


def evaluate_query(root, row, args):
    query = row["query"]
    means, candidates, member = checked_embeddings(root, row)
    scores = means @ candidates.T
    clean = np.asarray(row["esa_selected_candidate_ids"], dtype=np.int64)
    if not np.array_equal(scores.argmax(axis=1), clean):
        raise ValueError(f"Query {query}: cached embeddings do not reproduce ESA selections.")

    consensus = np.unique(clean).size == 1
    one_hot = np.eye(len(candidates), dtype=np.float64)[clean]
    candidate_metrics = {
        metric: np.array([entry[metric] for entry in row["candidates"]])
        for metric in METRICS
    }
    oracle = row["oracle_candidate_id"]

    # Deterministic releases can be evaluated exactly over the finite prior.
    clean_release = clean[:, None]
    public = np.full_like(clean_release, row["public_centroid_candidate_id"])
    # The saved report does not store this id. Candidate 0 is the direct summary.
    direct_id = row.get("direct_candidate_id", 0)
    direct = np.full_like(clean_release, direct_id)
    methods = {
        "direct": score_releases(
            direct, clean, candidate_metrics, oracle, 0.5, 0.0, 0
        ),
        "public_centroid": score_releases(
            public, clean, candidate_metrics, oracle, 0.5, 0.0, 0
        ),
        "esa_no_noise": score_releases(
            clean_release, clean, candidate_metrics, oracle,
            member_attack(clean_release, clean_release, member, len(candidates)),
            None, None,
        ),
    }

    for index, budget in enumerate(args.budgets):
        embedding_factor, embedding_bound = calibrate(means, budget)
        choice_factor, choice_bound = calibrate(one_hot, budget)

        # For unit-normalized candidates, ordering by cosine is equivalent
        # to ordering by dot product. Project the embedding noise into
        # candidate scores and avoid allocating a world x draws x d tensor.
        variants = (
            ("embedding_pac", scores, embedding_factor @ candidates.T, embedding_bound),
            ("decode_first_pac", one_hot, choice_factor, choice_bound),
        )
        for name, signal, factor, bound in variants:
            fit = release_scores(
                signal, factor, args.draws,
                np.random.default_rng([args.seed, query, index, 1]),
            )
            test = release_scores(
                signal, factor, args.draws,
                np.random.default_rng([args.seed, query, index, 2]),
            )
            if name == "decode_first_pac" and consensus:
                if bound != 0.0 or not np.all(test == clean[:, None]):
                    raise AssertionError(f"Query {query}: consensus release changed")

            attack = member_attack(fit, test, member, len(candidates))
            methods[f"{name}_{budget:g}"] = score_releases(
                test, clean, candidate_metrics, oracle, attack, bound, len(factor)
            )

    return {
        "query": query,
        "consensus": bool(consensus),
        "worlds": len(means),
        "candidate_count": len(candidates),
        "methods": methods,
    }


def aggregate(rows, budgets, seed):
    if not rows:
        return {"queries": 0}
    metrics = (*METRICS, "selection_flip_rate", "oracle_selection_rate", "teacher0_attack_accuracy")
    by_method = {}
    for name in rows[0]["methods"]:
        entries = [row["methods"][name] for row in rows]
        by_method[name] = {
            metric: float(np.mean([entry[metric] for entry in entries]))
            for metric in metrics
        }
        by_method[name]["max_observed_teacher0_attack_accuracy"] = max(
            entry["teacher0_attack_accuracy"] for entry in entries
        )
        bounds = [entry["trace_upper_bound_nats"] for entry in entries]
        by_method[name]["max_trace_upper_bound_nats"] = (
            max(bounds) if all(bound is not None for bound in bounds) else None
        )

    pairs = [("esa_no_noise", "public_centroid")]
    for budget in budgets:
        suffix = f"{budget:g}"
        embed = f"embedding_pac_{suffix}"
        decoded = f"decode_first_pac_{suffix}"
        pairs += [(decoded, embed), (embed, "public_centroid"), (decoded, "public_centroid")]

    samples = np.random.default_rng(seed).integers(
        len(rows), size=(10000, len(rows))
    )
    differences = {}
    for left, right in pairs:
        values = 100 * np.array([
            row["methods"][left]["rougeL"] - row["methods"][right]["rougeL"]
            for row in rows
        ])
        differences[f"{left}_minus_{right}"] = {
            "mean_rougeL_delta_points": float(values.mean()),
            "paired_bootstrap_95_ci_points": np.quantile(
                values[samples].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    return {"queries": len(rows), "methods": by_method, "paired_rougeL": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.02, 0.1])
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.draws < 2 or any(not math.isfinite(b) or b <= 0 for b in args.budgets):
        parser.error("Use at least two draws and positive finite budgets.")

    source = load_json(args.input_dir / "results.json")
    if len(source["rows"]) != 32 or source["completed_queries"] != 32:
        parser.error("Expected the completed 32-query no_noise_v2 report.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in source["rows"]:
        rows.append(evaluate_query(args.input_dir, row, args))
        print(
            f"Finished {len(rows)}/32 | query={row['query']} "
            f"| consensus={rows[-1]['consensus']}",
            flush=True,
        )

    summary = {
        "all": aggregate(rows, args.budgets, args.seed),
        "consensus": aggregate(
            [row for row in rows if row["consensus"]], args.budgets, args.seed
        ),
        "disputed": aggregate(
            [row for row in rows if not row["consensus"]], args.budgets, args.seed
        ),
    }
    out = args.out_dir / "results.json"
    save_json(out, {
        "input_dir": str(args.input_dir),
        "budgets": args.budgets,
        "draws_per_world_each_for_attack_fit_and_test": args.draws,
        "membership_event": "teacher 0 is included in the selected teacher subset",
        "attack_observation": "selected public candidate ID",
        "summary": summary,
        "rows": rows,
    })
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
