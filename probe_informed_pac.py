"""Finite-world PAC unit test with an informed membership attacker."""

import itertools
import json
import math
from pathlib import Path

import numpy as np


BUDGETS = (0.005, 0.02, 0.10)
OFFSETS = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])
INV_SQRT_2PI = 1 / math.sqrt(2 * math.pi)


def accuracy(values, queries):
    predicted = queries[None, :] >= np.atleast_1d(values)[:, None]
    return float(np.mean(predicted == (OFFSETS > 0)))


def discrete_attack(values, member):
    _, cells = np.unique(values, return_inverse=True)
    n_cells = int(cells.max()) + 1
    yes = np.bincount(cells[member], minlength=n_cells)
    no = np.bincount(cells[~member], minlength=n_cells)
    return float(np.maximum(yes, no).sum() / len(values))


def gaussian_accuracy(values, sigma, queries):
    # Integrate the probability of the correct decision over release noise.
    margins = (
        (queries[None, :] - values[:, None])
        * np.where(OFFSETS > 0, 1.0, -1.0)
        / sigma
    )
    return sum(
        0.5 * math.erfc(-float(x) / math.sqrt(2))
        for x in margins.flat
    ) / margins.size


def gaussian_attack(values, sigma, member):
    # Integrate the larger joint density for each possible release.
    # The two joint densities include their prior probability (1/2 each).
    lower = (values.min() - 9 * sigma) / sigma
    upper = (values.max() + 9 * sigma) / sigma
    grid = np.linspace(lower, upper, 1201)
    step = grid[1] - grid[0]
    kernel = np.exp(-0.5 * (grid[:, None] - values[None, :] / sigma) ** 2)
    yes = kernel[:, member].sum(axis=1)
    no = kernel[:, ~member].sum(axis=1)
    envelope = np.maximum(yes, no)
    integral = step * (envelope.sum() - (envelope[0] + envelope[-1]) / 2)
    return float(integral * INV_SQRT_2PI / len(values))


def run_setting(rng, pool_size, rules=24):
    subsets = np.array(list(itertools.combinations(range(pool_size), pool_size // 2)))
    member = (subsets == 0).any(axis=1)
    rows = []

    for _ in range(rules):
        truth = rng.uniform(25, 65)
        queries = truth + OFFSETS
        public = truth + rng.normal(0, 8)
        pool = truth + rng.normal(0, 6, size=pool_size)
        # Integer hundredths make equal discrete releases compare exactly.
        ticks = np.rint(pool * 100).astype(np.int64)
        sums = ticks[subsets].sum(axis=1)
        values = sums / (100 * subsets.shape[1])
        variance = float(np.var(values))

        row = {
            "public_only": {
                "boundary_accuracy": accuracy(public, queries),
                "informed_attack_accuracy": 0.5,
            },
            "all_candidate_records": {
                "boundary_accuracy": accuracy(ticks.mean() / 100, queries),
                "informed_attack_accuracy": 0.5,
            },
            "no_noise": {
                "boundary_accuracy": accuracy(values, queries),
                "informed_attack_accuracy": discrete_attack(sums, member),
            },
        }
        for width in (2, 5, 10):
            rounded = np.rint(values / width).astype(np.int64)
            row[f"round_{width}min"] = {
                "boundary_accuracy": accuracy(rounded * width, queries),
                "informed_attack_accuracy": discrete_attack(rounded, member),
            }

        for budget in BUDGETS:
            sigma = math.sqrt(variance / (2 * budget))
            if sigma == 0:
                utility = accuracy(values, queries)
                attack = 0.5
            else:
                utility = gaussian_accuracy(values, sigma, queries)
                attack = gaussian_attack(values, sigma, member)
            row[f"pac_{budget:g}"] = {
                "boundary_accuracy": utility,
                "informed_attack_accuracy": attack,
                "noise_sd_minutes": sigma,
                "mi_upper_bound_nats": budget,
            }
        rows.append(row)

    return {
        "candidate_records": pool_size,
        "records_per_world": subsets.shape[1],
        "worlds_per_rule": len(subsets),
        "rules": rules,
        "mean": {
            mode: {
                key: float(np.mean([row[mode][key] for row in rows]))
                for key in rows[0][mode]
            }
            for mode in rows[0]
        },
        "per_rule": rows,
    }


def main():
    rng = np.random.default_rng(42)
    results = [run_setting(rng, size) for size in (6, 8, 10, 12)]
    out = Path("outputs/informed_pac_unit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    for setting in results:
        print(
            f"\nCandidate records {setting['candidate_records']}, "
            f"worlds {setting['worlds_per_rule']}"
        )
        for mode, row in setting["mean"].items():
            print(
                f"{mode:24s} "
                f"utility={row['boundary_accuracy']:.2%}  "
                f"attack={row['informed_attack_accuracy']:.2%}"
            )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
