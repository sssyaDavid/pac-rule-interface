"""Matched session-level comparison for finite replacement-world ESA."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import logsumexp, ndtr, ndtri

METHODS = (
    "public_centroid",
    "nonprivate_world_esa",
    "consensus_then_public",
    "gaussian_dp_esa",
    "pac_mean_embedding",
    "pac_select_first",
)
METRICS = ("rouge1", "rouge2", "rougeL")


def load_cache(path):
    required = ("masks", "private", "replacement", "candidates", "rouge")
    with np.load(path, allow_pickle=False) as cache:
        missing = set(required) - set(cache.files)
        if missing:
            raise ValueError(f"Missing cache arrays: {sorted(missing)}")
        masks, private, replacement, candidates, rouge = (
            np.asarray(cache[key], dtype=np.float64) for key in required
        )

    if not all(np.isfinite(x).all()
               for x in (masks, private, replacement, candidates, rouge)):
        raise ValueError("Cache contains NaN or infinity.")
    if masks.ndim != 2 or not np.isin(masks, (0, 1)).all():
        raise ValueError("masks must be a [worlds, teachers] binary array.")

    worlds, teachers = masks.shape
    if worlds < 2 or teachers < 2:
        raise ValueError("Need at least two worlds and two teacher slots.")
    if not np.all(masks.sum(axis=1) * 2 == teachers):
        raise ValueError("Each world must activate exactly half the private slots.")
    if not np.all(masks.sum(axis=0) * 2 == worlds):
        raise ValueError("Every teacher membership prior must be 0.5.")
    mask_keys = {tuple(row) for row in masks}
    if len(mask_keys) != worlds or any(
        tuple(1 - row) not in mask_keys for row in masks
    ):
        raise ValueError("World masks must be unique and complement paired.")

    if private.ndim != 3 or replacement.shape != private.shape:
        raise ValueError("private and replacement must share shape [Q, M, D].")
    queries, width, dim = private.shape
    if queries == 0 or width != teachers or dim == 0:
        raise ValueError("Teacher embedding dimensions do not match masks.")
    if (
        candidates.ndim != 3
        or candidates.shape[0] != queries
        or candidates.shape[2] != dim
        or candidates.shape[1] < 2
    ):
        raise ValueError("candidates must have shape [Q, K, D], with K >= 2.")
    if rouge.shape != (*candidates.shape[:2], 3):
        raise ValueError("rouge must have shape [Q, K, 3].")
    if np.any((rouge < 0) | (rouge > 1)):
        raise ValueError("ROUGE scores must be in [0, 1].")

    def normalize(array):
        norms = np.linalg.norm(array, axis=-1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Cache contains a zero embedding.")
        return array / norms

    return masks, normalize(private), normalize(replacement), normalize(candidates), rouge


def binary_mi_budget(target):
    return math.log(2) + target * math.log(target) + (1 - target) * math.log(1 - target)


def matched_dp_sigma(masks, session_length, target):
    """Data-independent Gaussian noise matched on balanced membership risk.

    Couple the two conditional world mixtures using a mask-only assignment.
    Each paired Gaussian transcript has sensitivity bounded by the number of
    changed slots. The mixture TV bound follows by convexity.
    """
    teachers = masks.shape[1]
    hamming = np.abs(masks[:, None] - masks[None, :]).sum(axis=-1)
    distances = []
    for teacher in range(teachers):
        out = np.flatnonzero(masks[:, teacher] == 0)
        inc = np.flatnonzero(masks[:, teacher] == 1)
        costs = hamming[np.ix_(out, inc)]
        rows, cols = linear_sum_assignment(costs)
        distances.append(costs[rows, cols])

    sensitivity = 2 * math.sqrt(session_length) * np.asarray(distances) / teachers

    def risk(sigma):
        return float(ndtr(sensitivity / (2 * sigma)).mean(axis=1).max())

    hi = float(sensitivity.max()) / (2 * ndtri(target))
    sigma = brentq(lambda value: risk(value) - target, hi * 1e-8, hi * 2)
    return sigma, risk(sigma)


def pac_step(values, log_posterior, true_world, budget, rng):
    """Sample one Gaussian PAC release and update the internal posterior."""
    if np.all(values == values[0]):
        return values[0], log_posterior, False

    posterior = np.exp(log_posterior)
    centered = values - posterior @ values
    weighted = np.sqrt(posterior[:, None]) * centered
    _, singular, right = np.linalg.svd(weighted, full_matrices=False)
    positive = singular > singular[0] * max(weighted.shape) * np.finfo(float).eps
    singular = singular[positive]
    basis = right[positive].T
    if not len(singular):
        raise FloatingPointError("Nonconstant world outputs with zero numerical rank.")

    std = np.sqrt(singular * singular.sum() / (2 * budget))
    coordinates = centered @ basis
    # Guard against treating a genuine world difference as a zero-noise direction.
    residual = centered - coordinates @ basis.T
    if np.max(np.abs(residual)) > 1e-10:
        raise FloatingPointError("Numerical PAC subspace dropped a world difference.")

    noise_coordinates = rng.normal(size=len(std)) * std
    observed = coordinates[true_world] + noise_coordinates
    likelihood = -0.5 * np.sum(((observed - coordinates) / std) ** 2, axis=1)
    updated = log_posterior + likelihood
    updated -= logsumexp(updated)
    return values[true_world] + basis @ noise_coordinates, updated, True


def bootstrap_difference(left, right, subset, repeats, rng):
    # Rows are independent sessions. Resample whole sessions because all
    # queries in a session share a secret world and the PAC posterior.
    delta = (left - right) * subset[None, :, None]
    count = int(subset.sum())
    if count == 0:
        return None
    by_session = delta.sum(axis=1) / count
    indices = rng.integers(0, len(by_session), size=(repeats, len(by_session)))
    sampled = by_session[indices].mean(axis=1)
    interval = np.quantile(sampled, [0.025, 0.975], axis=0) * 100
    return {
        metric: {
            "difference_pp": float(by_session[:, j].mean() * 100),
            "simulation_ci95_pp": interval[:, j].tolist(),
        }
        for j, metric in enumerate(METRICS)
    }


def evaluate(args):
    masks, private, replacement, candidates, rouge = load_cache(args.cache)
    worlds, teachers = masks.shape
    queries, pool_size, dim = candidates.shape
    rng = np.random.default_rng(args.seed)

    # Every world uses M responses, with each slot choosing private or public.
    means = (
        replacement.mean(axis=1)[:, None, :]
        + np.einsum("wm,qmd->qwd", masks, private - replacement) / teachers
    )
    picks = np.einsum("qwd,qkd->qwk", means, candidates).argmax(axis=2)
    public_picks = np.einsum(
        "qd,qkd->qk", candidates.mean(axis=1), candidates
    ).argmax(axis=1)
    disagreement = np.any(picks != picks[:, :1], axis=1)
    fallback_picks = np.where(disagreement, public_picks, picks[:, 0])
    one_hot = np.eye(pool_size)[picks]
    total_budget = binary_mi_budget(args.mia)
    step_budget = total_budget / queries
    dp_sigma, dp_bound = matched_dp_sigma(masks, queries, args.mia)

    scores = {
        name: np.empty((args.sessions, queries, 3)) for name in METHODS
    }
    posterior_score = {
        name: np.empty((args.sessions, teachers))
        for name in ("gaussian_dp_esa", "pac_mean_embedding", "pac_select_first")
    }
    charged = {name: 0 for name in ("pac_mean_embedding", "pac_select_first")}

    for run in range(args.sessions):
        true_world = rng.integers(worlds)
        prior = np.full(worlds, -math.log(worlds))
        log_dp, log_mean, log_select = prior.copy(), prior.copy(), prior.copy()

        for q in range(queries):
            dp_release = means[q, true_world] + rng.normal(0, dp_sigma, dim)
            log_dp -= 0.5 * np.sum(((dp_release - means[q]) / dp_sigma) ** 2, axis=1)
            log_dp -= logsumexp(log_dp)

            mean_release, log_mean, paid_mean = pac_step(
                means[q], log_mean, true_world, step_budget, rng
            )
            select_release, log_select, paid_select = pac_step(
                one_hot[q], log_select, true_world, step_budget, rng
            )
            charged["pac_mean_embedding"] += int(paid_mean)
            charged["pac_select_first"] += int(paid_select)

            selected = (
                public_picks[q],
                picks[q, true_world],
                fallback_picks[q],
                (candidates[q] @ dp_release).argmax(),
                (candidates[q] @ mean_release).argmax(),
                select_release.argmax(),
            )
            for name, index in zip(METHODS, selected):
                scores[name][run, q] = rouge[q, index]

        for name, log_posterior in (
            ("gaussian_dp_esa", log_dp),
            ("pac_mean_embedding", log_mean),
            ("pac_select_first", log_select),
        ):
            probability = np.exp(log_posterior) @ masks
            posterior_score[name][run] = np.maximum(probability, 1 - probability)

        if (run + 1) % 25 == 0 or run + 1 == args.sessions:
            print(f"Completed {run + 1}/{args.sessions} sessions", flush=True)

    all_queries = np.ones(queries, dtype=bool)
    report = {
        "cache": str(args.cache),
        "queries_per_session": queries,
        "simulated_sessions": args.sessions,
        "worlds": worlds,
        "teachers": teachers,
        "public_candidates": pool_size,
        "disagreement_queries": int(disagreement.sum()),
        "mia_target": args.mia,
        "pac_session_mi_upper_bound_nats": total_budget,
        "pac_per_charged_query_nats": step_budget,
        "gaussian_dp_sigma": dp_sigma,
        "gaussian_dp_session_membership_upper_bound": dp_bound,
        "attack_observation": "internal noisy vectors, not just released texts",
        "interval_scope": "Monte Carlo uncertainty on the fixed cached queries",
        "results": {},
        "comparisons": {},
    }
    for name in METHODS:
        entry = {
            "all": dict(zip(METRICS, (scores[name].mean(axis=(0, 1)) * 100).tolist())),
            "disputed": (
                dict(zip(METRICS, (scores[name][:, disagreement].mean(axis=(0, 1)) * 100).tolist()))
                if disagreement.any() else None
            ),
        }
        if name in posterior_score:
            membership = posterior_score[name].mean(axis=0)
            entry["internal_attack_mean"] = float(membership.mean())
            entry["internal_attack_worst_teacher"] = float(membership.max())
        if name in charged:
            entry["mean_charged_queries_per_session"] = charged[name] / args.sessions
            entry["mean_accounted_nats"] = charged[name] * step_budget / args.sessions
        report["results"][name] = entry

    for left, right in (
        ("pac_select_first", "gaussian_dp_esa"),
        ("pac_mean_embedding", "gaussian_dp_esa"),
        ("pac_select_first", "pac_mean_embedding"),
        ("pac_select_first", "consensus_then_public"),
        ("nonprivate_world_esa", "public_centroid"),
        ("nonprivate_world_esa", "consensus_then_public"),
    ):
        report["comparisons"][f"{left}_minus_{right}"] = {
            "all": bootstrap_difference(
                scores[left], scores[right], all_queries, args.bootstrap, rng
            ),
            "disputed": bootstrap_difference(
                scores[left], scores[right], disagreement, args.bootstrap, rng
            ),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("\nMethod                         ROUGE-1  ROUGE-2  ROUGE-L  Disputed-L")
    for name, result in report["results"].items():
        a = result["all"]
        disputed = result["disputed"]
        d = f"{disputed['rougeL']:.2f}" if disputed else "NA"
        print(f"{name:29} {a['rouge1']:7.2f} {a['rouge2']:8.2f} {a['rougeL']:8.2f} {d:>11}")
    print(f"\nResults: {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mia", type=float, default=0.60)
    parser.add_argument("--sessions", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if not 0.5 < args.mia < 1:
        parser.error("--mia must be in (0.5, 1).")
    if args.sessions < 2 or args.bootstrap < 1:
        parser.error("Use at least two sessions and one bootstrap draw.")
    if not args.cache.is_file():
        parser.error(f"Vector cache does not exist: {args.cache}")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    evaluate(args)


if __name__ == "__main__":
    main()
