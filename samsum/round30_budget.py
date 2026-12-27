"""Round 30 privacy-budget schedules. Allocations depend only on the public prior."""
from __future__ import annotations

import numpy as np

import round30_core as C


def schedule(picks_qw, total_budget, name: str, alpha: float = 1.0) -> dict:
    if name == "P0":
        budgets = C.allocate_budgets(picks_qw, total_budget, "uniform")
    elif name == "P1":
        budgets = C.allocate_budgets(picks_qw, total_budget, "active_uniform")
    elif name == "P2":
        budgets = C.allocate_budgets(picks_qw, total_budget, "entropy", alpha=alpha)
    else:
        raise ValueError(name)
    unanimous = np.all(picks_qw == picks_qw[:, :1], axis=1)
    return {
        "name": name,
        "alpha": alpha,
        "budgets": budgets,
        "sum": float(budgets.sum()),
        "n_zero": int(np.sum(budgets <= 0)),
        "n_unanimous": int(unanimous.sum()),
        "n_active": int((~unanimous).sum()),
        "feasible": bool(budgets.sum() <= total_budget + 1e-12),
    }
