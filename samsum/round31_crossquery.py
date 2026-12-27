"""Static cross-query value of information for the fixed Round 31 workload."""
from __future__ import annotations

import math

import numpy as np

import round28_core as C28
import round30_core as C30
import round31_core as C


def _map_acc(posterior, picks_w):
    q = C30.winner_distribution(posterior, picks_w)
    return float(q.max())


def estimate_cross_voi(data, query, budget, n_mc, rng, future_ids):
    """Expected MAP-accuracy gain on query and later queries after one protected observation.

    Uses the initial prior and simulated observations only. Future true releases are not read.
    """
    future_ids = list(future_ids)
    log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
    post = C30.posterior_from_log(log_post)
    base = sum(_map_acc(post, data["picks"][k]) for k in future_ids)
    values = data["onehot"][query]
    if budget <= 0 or np.all(values == values[0]):
        return {"cross_voi": 0.0, "direct_voi": 0.0, "indirect_voi": 0.0}
    totals = []
    directs = []
    for _ in range(n_mc):
        s = int(rng.choice(C.N_WORLDS, p=post))
        released, new_log, paid, rank = C28.pac_step_diag(values, log_post, s, budget, rng)
        new_log = C30.normalize_log_posterior(new_log)
        new_post = C30.posterior_from_log(new_log)
        after = sum(_map_acc(new_post, data["picks"][k]) for k in future_ids)
        direct = _map_acc(new_post, data["picks"][query]) - _map_acc(post, data["picks"][query])
        totals.append(after - base)
        directs.append(direct)
    cross = float(np.mean(totals))
    direct = float(np.mean(directs))
    return {"cross_voi": cross, "direct_voi": direct, "indirect_voi": cross - direct}
