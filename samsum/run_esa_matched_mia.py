"""Compare DP and PAC ESA at matched teacher-membership success bounds."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_dp_pac_ksa_esa import gaussian_sigma
from run_esa_pac_cached import calibrate, member_attack, release_scores


TARGETS = (0.55, 0.60, 0.65)
METRICS = ("rouge1", "rouge2", "rougeL")


def paired_worlds(teachers, size, pairs, rng):
    """Couple each member world to one replacement-adjacent nonmember world."""
    masks = np.zeros((2 * pairs, teachers), dtype=bool)
    for pair in range(pairs):
        chosen = rng.choice(np.arange(1, teachers), size=size, replace=False)
        common, replacement = chosen[:-1], int(chosen[-1])
        masks[2 * pair:2 * pair + 2, common] = True
        masks[2 * pair, 0] = True
        masks[2 * pair + 1, replacement] = True

    member = masks[:, 0]
    assert np.all(masks.sum(axis=1) == size)
    assert np.all(np.sum(masks[::2] != masks[1::2], axis=1) == 2)
    assert np.array_equal(member, np.arange(len(masks)) % 2 == 0)
    return masks, member


def parameters(target, delta):
    # PAC: B = ln(2) - h(target).
    budget = (
        math.log(2)
        + target * math.log(target)
        + (1 - target) * math.log1p(-target)
    )
    # DP: target = (exp(epsilon) + delta) / (1 + exp(epsilon)).
    epsilon = math.log((target - delta) / (1 - target))
    return budget, epsilon


def score(selected, candidate_metrics, clean, attack, bound=None):
    return {
        **{
            name: float(candidate_metrics[selected, index].mean())
            for index, name in enumerate(METRICS)
        },
        "teacher0_attack_accuracy": attack,
        "selection_flip_rate": float(np.mean(selected != clean[:, None])),
        "pac_trace_upper_bound_nats": bound,
    }


def evaluate(row, root, args, settings):
    query = row["query"]
    with np.load(
        root / f"query_{query:03d}_embeddings.npz", allow_pickle=False
    ) as archive:
        teachers = archive["teacher_embeddings"].astype(np.float64)
        candidates = archive["candidate_embeddings"].astype(np.float64)

    if (
        teachers.ndim != 2 or candidates.ndim != 2
        or teachers.shape[1] != candidates.shape[1]
        or len(candidates) != len(row["candidates"])
        or not np.isfinite(teachers).all()
        or not np.isfinite(candidates).all()
    ):
        raise ValueError(f"Query {query}: invalid cached embeddings.")
    if not np.allclose(np.linalg.norm(candidates, axis=1), 1, atol=1e-5):
        raise ValueError(f"Query {query}: candidate embeddings must have unit norm.")
    if not 1 <= args.teachers_per_world < len(teachers):
        raise ValueError(f"Query {query}: too few teachers for a replacement pair.")

    # Enforce the teacher norm bound used by the DP sensitivity calculation.
    teachers = teachers / np.maximum(
        np.linalg.norm(teachers, axis=1, keepdims=True), 1
    )
    masks, member = paired_worlds(
        len(teachers), args.teachers_per_world, args.pairs,
        np.random.default_rng([args.seed, query, 0]),
    )
    means = masks @ teachers / args.teachers_per_world
    similarities = means @ candidates.T
    clean = similarities.argmax(axis=1)
    consensus = bool(np.unique(clean).size == 1)
    choice_vectors = np.eye(len(candidates), dtype=np.float64)[clean]
    public_id = int((candidates.mean(axis=0) @ candidates.T).argmax())
    candidate_metrics = np.array([
        [candidate[key] for key in METRICS] for candidate in row["candidates"]
    ])

    public = np.full((len(clean), 1), public_id, dtype=np.int64)
    clean_release = clean[:, None]
    methods = {
        "public_centroid": score(public, candidate_metrics, clean, 0.5),
        "no_noise_esa": score(
            clean_release, candidate_metrics, clean,
            member_attack(clean_release, clean_release, member, len(candidates)),
        ),
        "consensus_then_public": score(
            clean_release if consensus else public,
            candidate_metrics, clean, 0.5, 0.0,
        ),
    }

    for index, (target, settings_at_target) in enumerate(settings.items()):
        budget = settings_at_target["pac_budget_nats"]
        sigma = settings_at_target["dp_gaussian_sd_per_coordinate"]
        embedding_factor, embedding_bound = calibrate(means, budget)
        choice_factor, choice_bound = calibrate(choice_vectors, budget)

        # Dot-product ranking equals cosine ranking for normalized candidates.
        # Project Gaussian embedding noise into candidate-score coordinates.
        variants = (
            ("dp_esa", similarities, sigma * candidates.T, None),
            (
                "pac_esa", similarities,
                embedding_factor @ candidates.T, embedding_bound,
            ),
            ("decode_first_pac", choice_vectors, choice_factor, choice_bound),
        )
        for variant, signal, factor, bound in variants:
            fit = release_scores(
                signal, factor, args.draws,
                np.random.default_rng([args.seed, query, index, 1]),
            )
            test = release_scores(
                signal, factor, args.draws,
                np.random.default_rng([args.seed, query, index, 2]),
            )
            attack = member_attack(fit, test, member, len(candidates))
            methods[f"{variant}_{target}"] = score(
                test, candidate_metrics, clean, attack, bound,
            )

    return {
        "query": query,
        "consensus": consensus,
        "world_masks": masks.astype(int).tolist(),
        "methods": methods,
    }


def summarize(rows, settings, seed):
    if not rows:
        return {"queries": 0}
    names = rows[0]["methods"]
    metrics = (*METRICS, "teacher0_attack_accuracy", "selection_flip_rate")
    means = {
        name: {
            metric: float(np.mean([row["methods"][name][metric] for row in rows]))
            for metric in metrics
        }
        for name in names
    }

    bootstrap = np.random.default_rng(seed).integers(
        len(rows), size=(10000, len(rows))
    )
    comparisons = {}
    for target in settings:
        for left, right in (
            (f"pac_esa_{target}", f"dp_esa_{target}"),
            (f"decode_first_pac_{target}", f"dp_esa_{target}"),
            (f"pac_esa_{target}", "consensus_then_public"),
            (f"decode_first_pac_{target}", "consensus_then_public"),
        ):
            diff = 100 * np.array([
                row["methods"][left]["rougeL"] - row["methods"][right]["rougeL"]
                for row in rows
            ])
            comparisons[f"{left}_minus_{right}"] = {
                "mean_delta_points": float(diff.mean()),
                "paired_bootstrap_95_ci_points": np.quantile(
                    diff[bootstrap].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            }
    return {"queries": len(rows), "methods": means, "paired_rougeL": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--teachers-per-world", type=int, default=12)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--delta", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.pairs < 1 or args.draws < 2 or not 0 < args.delta < 0.1:
        parser.error("Check --pairs, --draws, and --delta.")

    source = json.loads(args.input.read_text(encoding="utf-8"))
    source_rows = source["rows"]
    if len(source_rows) != 32 or len({row["query"] for row in source_rows}) != 32:
        parser.error("Expected the completed 32-query ESA report.")
    if args.teachers_per_world != source["teachers_per_world"]:
        parser.error("Match the source report's number of teachers per world.")

    sensitivity = 2 / args.teachers_per_world
    settings = {}
    for target in TARGETS:
        budget, epsilon = parameters(target, args.delta)
        settings[f"{target:.2f}"] = {
            "theoretical_mia_success_upper_bound": target,
            "pac_budget_nats": budget,
            "dp_epsilon_per_query": epsilon,
            "dp_delta_per_query": args.delta,
            "dp_gaussian_sd_per_coordinate": gaussian_sigma(
                sensitivity, epsilon, args.delta
            ),
        }

    rows = []
    for row in source_rows:
        rows.append(evaluate(row, args.input.parent, args, settings))
        print(f"Finished {len(rows)}/{len(source_rows)}", flush=True)

    groups = {
        "all": rows,
        "consensus": [row for row in rows if row["consensus"]],
        "disputed": [row for row in rows if not row["consensus"]],
    }
    summary = {
        group: summarize(items, settings, args.seed + index)
        for index, (group, items) in enumerate(groups.items())
    }
    result = {
        "source": str(args.input),
        "primary_mia_target": 0.60,
        "membership_event": "teacher 0 is included in a single query release",
        "teacher_replacement_sensitivity": sensitivity,
        "draws_per_world_each_for_attack_fit_and_test": args.draws,
        "settings": settings,
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    for group in ("all", "disputed"):
        result = summary[group]
        print(f"\n{group}: {result['queries']} queries")
        if not result["queries"]:
            continue
        for target in settings:
            name = f"pac_esa_{target}_minus_dp_esa_{target}"
            diff = result["paired_rougeL"][name]
            lo, hi = diff["paired_bootstrap_95_ci_points"]
            dp = result["methods"][f"dp_esa_{target}"]["rougeL"] * 100
            pac = result["methods"][f"pac_esa_{target}"]["rougeL"] * 100
            print(
                f"MIA upper bound {float(target):.0%} | DP {dp:.2f} | PAC {pac:.2f} "
                f"| delta {diff['mean_delta_points']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            )
    print(f"\nSaved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
