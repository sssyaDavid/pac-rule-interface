"""Compare DP and PAC in KSA and ESA on the same 32 SAMSum queries."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from run_esa_pac_cached import release_scores, member_attack


METRICS = ("rouge1", "rouge2", "rougeL")
SQRT_TWO = math.sqrt(2.0)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def by_query(report):
    rows = report["rows"]
    indexed = {int(row["query"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate query IDs in a source report.")
    return indexed


def normal_cdf(x):
    return 0.5 * math.erfc(-x / SQRT_TWO)


def gaussian_sigma(sensitivity, epsilon, delta):
    """Calibrate isotropic Gaussian noise using its exact DP privacy profile."""
    def privacy_delta(sigma):
        mu = sensitivity / sigma
        return (
            normal_cdf(mu / 2 - epsilon / mu)
            - math.exp(epsilon) * normal_cdf(-mu / 2 - epsilon / mu)
        )

    low, high = 0.0, sensitivity
    while privacy_delta(high) > delta:
        high *= 2
    for _ in range(80):
        middle = (low + high) / 2
        if privacy_delta(middle) > delta:
            low = middle
        else:
            high = middle
    return high


def ksa_metrics(row, method):
    samples = row["methods"][method]["summaries"]
    return {
        metric: float(np.mean([sample[metric] for sample in samples]))
        for metric in METRICS
    }


def evaluate_dp_esa(query, row, archive_path, sigma, draws, seed, expected_teachers):
    with np.load(archive_path, allow_pickle=False) as archive:
        means = archive["world_means"].astype(np.float64)
        candidates = archive["candidate_embeddings"].astype(np.float64)
        teacher_vectors = archive["teacher_embeddings"].astype(np.float64)
        masks = archive["world_masks"]
        labels = archive["member_labels"].astype(bool)

    if (
        not np.isin(masks, [0, 1]).all()
        or not (masks.sum(axis=1) == expected_teachers).all()
        or not np.array_equal(labels, masks[:, 0] == 1)
        or np.count_nonzero(labels) * 2 != len(labels)
    ):
        raise ValueError(f"Query {query}: inconsistent teacher-subset prior.")
    if not np.allclose(np.linalg.norm(candidates, axis=1), 1.0, atol=1e-5):
        raise ValueError(f"Query {query}: candidate embeddings are not unit vectors.")
    if np.any(np.linalg.norm(teacher_vectors, axis=1) > 1.0 + 1e-5):
        raise ValueError(f"Query {query}: teacher embeddings exceed the norm bound.")

    scores = means @ candidates.T
    clean = scores.argmax(axis=1)
    if not np.array_equal(clean, row["esa_selected_candidate_ids"]):
        raise ValueError(f"Query {query}: noisy run does not match the cached clean ranking.")

    # If N ~ N(0, sigma^2 I), the noise in candidate dot products is
    # N @ candidates.T. The factor below samples exactly that noise.
    factor = sigma * candidates.T
    fit = release_scores(
        scores, factor, draws, np.random.default_rng([seed, query, 1])
    )
    test = release_scores(
        scores, factor, draws, np.random.default_rng([seed, query, 2])
    )
    metrics = {
        name: float(np.array([entry[name] for entry in row["candidates"]])[test].mean())
        for name in METRICS
    }
    return {
        **metrics,
        "selection_flip_rate": float(np.mean(test != clean[:, None])),
        "teacher0_attack_accuracy": member_attack(
            fit, test, labels, len(candidates)
        ),
    }


def aggregate(rows, seed):
    names = rows[0]["methods"]
    summary = {
        name: {
            metric: float(np.mean([row["methods"][name][metric] for row in rows]))
            for metric in METRICS
        }
        for name in names
    }
    samples = np.random.default_rng(seed).integers(
        len(rows), size=(10000, len(rows))
    )
    differences = {}
    for a, b in (
        ("pac_ksa", "dp_ksa"),
        ("pac_esa", "dp_esa"),
        ("dp_esa", "dp_ksa"),
        ("pac_esa", "pac_ksa"),
        ("dp_esa", "public_centroid"),
        ("pac_esa", "public_centroid"),
    ):
        deltas = 100 * np.array([
            row["methods"][a]["rougeL"] - row["methods"][b]["rougeL"]
            for row in rows
        ])
        differences[f"{a}_minus_{b}"] = {
            "mean_rougeL_delta_points": float(deltas.mean()),
            "paired_bootstrap_95_ci_points": np.quantile(
                deltas[samples].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    return {"methods": summary, "paired_rougeL": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ksa", required=True, type=Path)
    parser.add_argument("--esa-dir", required=True, type=Path)
    parser.add_argument("--pac-esa", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epsilon", type=float, default=1.65)
    parser.add_argument("--delta", type=float, default=5e-5)
    parser.add_argument("--budget", type=float, default=0.02)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.epsilon <= 100 or not 0 < args.delta < 1:
        parser.error("Use 0 < epsilon <= 100 and 0 < delta < 1.")
    if not math.isfinite(args.budget) or args.budget <= 0 or args.draws < 2:
        parser.error("Use a positive finite PAC budget and at least two draws.")

    ksa = read(args.ksa)
    esa = read(args.esa_dir / "results.json")
    pac = read(args.pac_esa)
    ksa_rows, esa_rows, pac_rows = map(by_query, (ksa, esa, pac))
    if not (ksa_rows.keys() == esa_rows.keys() == pac_rows.keys()) or len(esa_rows) != 32:
        raise ValueError("Expected the same 32 query IDs in all three input reports.")

    if Path(pac["input_dir"]).resolve() != args.esa_dir.resolve():
        raise ValueError("PAC-ESA report was produced from a different cache directory.")
    ksa_cfg = ksa["configuration"]
    if (
        ksa_cfg["teachers_per_world"] != esa["teachers_per_world"]
        or ksa_cfg["worlds"] != esa["worlds_per_query"]
    ):
        raise ValueError("KSA and ESA use different world sizes.")

    teachers = esa["teachers_per_world"]
    sensitivity = 2.0 / teachers
    sigma = gaussian_sigma(sensitivity, args.epsilon, args.delta)
    print(f"DP-ESA: sensitivity={sensitivity:.6g}, sigma={sigma:.6g}", flush=True)

    dp_key = f"dp_{args.epsilon:g}"
    ksa_pac_key = f"pac_{args.budget:g}"
    esa_pac_key = f"embedding_pac_{args.budget:g}"
    rows = []
    for query in sorted(esa_rows):
        k, e, p = ksa_rows[query], esa_rows[query], pac_rows[query]
        if k["reference"] != e["reference"]:
            raise ValueError(f"Query {query}: KSA and ESA references differ.")

        dp_esa = evaluate_dp_esa(
            query, e, args.esa_dir / f"query_{query:03d}_embeddings.npz",
            sigma, args.draws, args.seed, teachers,
        )
        rows.append({
            "query": query,
            "methods": {
                "dp_ksa": ksa_metrics(k, dp_key),
                "pac_ksa": ksa_metrics(k, ksa_pac_key),
                "dp_esa": dp_esa,
                "pac_esa": p["methods"][esa_pac_key],
                "direct": e["methods"]["direct"],
                "public_centroid": e["methods"]["public_centroid"],
                "ksa_no_noise": ksa_metrics(k, "no_noise"),
                "esa_no_noise": e["methods"]["esa_no_noise"],
            },
        })
        print(f"Finished {len(rows)}/32", flush=True)

    summary = aggregate(rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "dp_esa_epsilon_per_query": args.epsilon,
        "dp_esa_delta_per_query": args.delta,
        "dp_esa_teacher_replacement_sensitivity": sensitivity,
        "dp_esa_gaussian_sd_per_coordinate": sigma,
        "pac_budget_nats": args.budget,
        "summary": summary,
        "rows": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
