"""Round 29 cache loading, worlds, decision utilities, baselines, and metrics.

Existing-set exploratory study on the Round 27 SAMSum caches. No LLM generation.
Candidate selection never reads a reference summary.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / ".deps"))

import round27_core as C27  # noqa: E402
import round28_core as C28  # noqa: E402
from compare_replacement_esa import binary_mi_budget  # noqa: E402

ROUND = 29
N_TEACHERS = 100
N_PAC_GROUPS = 200
N_CANDIDATES = 100
N_WORLDS = 128
SESSION_LENGTH = 100
CONFIG_PATH = REPO / "configs" / "round29" / "config_round29.json"
R27_OUT = REPO / "outputs" / "samsum" / "round27"
R28_OUT = REPO / "outputs" / "samsum" / "round28"


def load_config(path=None) -> dict:
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))


def out_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    p = REPO / cfg["out"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def log(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def write_json(path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(path) -> str:
    return C27.sha256_file(path)


def git_commit() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def json_safe(o):
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return None if not math.isfinite(x) else x
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def mi_budget_for_bound(t: float) -> float:
    if t <= 0.5:
        return 0.0
    return float(binary_mi_budget(t))


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log(p) - (1.0 - p) * math.log(1.0 - p))


# --------------------------------------------------------------------------- cache
def load_main_cache():
    plan, arrays, hashes, refs, cands = C28.load_round27_arrays(R27_OUT)
    worlds = C28.build_worlds(arrays)
    rouge = arrays["cand_rouge_plain"]  # [Q, K, 3]
    return {
        "plan": plan,
        "arrays": arrays,
        "hashes": hashes,
        "refs": refs,
        "cands": cands,
        "worlds": worlds,
        "rouge": rouge,
        "cand": arrays["cand_emb"],
        "teachers": arrays["pac_emb"],
    }


def utility_tensors(worlds: dict, cand: np.ndarray):
    """Inner-product and cosine utilities. Ranking convention is inner product."""
    means = worlds["means"]  # [Q, W, D]
    inner = np.einsum("qwd,qkd->qwk", means, cand)
    mean_norm = np.linalg.norm(means, axis=2, keepdims=True)
    cosine = inner / np.maximum(mean_norm, 1e-15)
    picks_inner = inner.argmax(axis=2)
    picks_cosine = cosine.argmax(axis=2)
    return {
        "inner": inner,
        "cosine": cosine,
        "picks_inner": picks_inner,
        "picks_cosine": picks_cosine,
        "ranking_agreement": float(np.mean(picks_inner == picks_cosine)),
        "mean_norm": mean_norm[..., 0],
    }


def text_agreement_matrix(cands) -> np.ndarray:
    """same[q, i, j] = candidate texts i and j are identical."""
    nq, nk = len(cands), len(cands[0])
    same = np.zeros((nq, nk, nk), dtype=bool)
    for q, texts in enumerate(cands):
        index = {}
        for j, t in enumerate(texts):
            index.setdefault(t, []).append(j)
        for ids in index.values():
            for i in ids:
                same[q, i, ids] = True
    return same


# --------------------------------------------------------------------------- metrics
def rouge_of_picks(picks, rouge):
    picks = np.asarray(picks)
    q = np.arange(rouge.shape[0])
    if picks.ndim == 1:
        return rouge[q, picks]
    if picks.ndim == 2:
        # [Q, S] or [sessions, Q]
        raise ValueError("use explicit helpers for 2-d picks")
    return rouge[np.arange(rouge.shape[0])[None, :], picks]


def decision_metrics(picks, true_picks, inner, cosine, cand, same_text, disagree_mask):
    """picks/true_picks: [Q] or [N, Q]. Returns dict of arrays or scalars."""
    picks = np.asarray(picks)
    true_picks = np.asarray(true_picks)
    single = picks.ndim == 1
    if single:
        picks = picks[None, :]
        if true_picks.ndim == 1:
            true_picks = true_picks[None, :]
    n, nq = picks.shape
    q = np.arange(nq)
    index_hit = picks == true_picks
    text_hit = np.zeros_like(index_hit)
    regret = np.zeros((n, nq), dtype=np.float64)
    regret_cos = np.zeros((n, nq), dtype=np.float64)
    sem = np.zeros((n, nq), dtype=np.float64)
    nregret = np.zeros((n, nq), dtype=np.float64)
    for i in range(n):
        tp = true_picks[i] if true_picks.shape[0] == n else true_picks[0]
        text_hit[i] = same_text[q, picks[i], tp]
        # utilities under the world that produced true_picks
        # caller must pass inner/cosine already indexed to the evaluated world: [Q, K]
        u = inner[q, picks[i]]
        ustar = inner[q, tp]
        regret[i] = ustar - u
        uc = cosine[q, picks[i]]
        ucstar = cosine[q, tp]
        regret_cos[i] = ucstar - uc
        sem[i] = np.einsum("qd,qd->q", cand[q, tp], cand[q, picks[i]])
        span = inner.max(axis=1) - inner.min(axis=1)
        nregret[i] = np.where(span > 1e-12, regret[i] / span, 0.0)
    out = {
        "decision_fidelity_index": index_hit.mean(axis=1),
        "decision_fidelity_text": text_hit.mean(axis=1),
        "semantic_regret": regret.mean(axis=1),
        "semantic_regret_median": np.median(regret, axis=1),
        "semantic_regret_p90": np.quantile(regret, 0.90, axis=1),
        "semantic_regret_p95": np.quantile(regret, 0.95, axis=1),
        "semantic_regret_worst": regret.max(axis=1),
        "normalized_regret": nregret.mean(axis=1),
        "semantic_fidelity": sem.mean(axis=1),
        "cosine_regret": regret_cos.mean(axis=1),
        "per_query_regret": regret,
        "per_query_fidelity": index_hit.astype(np.float64),
        "per_query_semfid": sem,
    }
    if disagree_mask is not None and disagree_mask.any():
        out["decision_fidelity_index_disagree"] = index_hit[:, disagree_mask].mean(axis=1)
        out["decision_fidelity_text_disagree"] = text_hit[:, disagree_mask].mean(axis=1)
        out["semantic_regret_disagree"] = regret[:, disagree_mask].mean(axis=1)
    if single:
        return {k: (v[0] if np.ndim(v) else v) for k, v in out.items()}
    return out


def summarize_regret(regret_q: np.ndarray) -> dict:
    r = np.asarray(regret_q, dtype=np.float64).reshape(-1)
    return {
        "mean": float(r.mean()),
        "median": float(np.median(r)),
        "p90": float(np.quantile(r, 0.90)),
        "p95": float(np.quantile(r, 0.95)),
        "worst": float(r.max()),
    }


def ranking_stability(inner, picks, cand, rouge_l):
    """Per-query ranking statistics from the finite world prior. inner: [Q,W,K]."""
    nq, nw, nk = inner.shape
    order = np.argsort(-inner, axis=2)
    top1 = np.take_along_axis(inner, order[:, :, :1], axis=2)[:, :, 0]
    top2 = np.take_along_axis(inner, order[:, :, 1:2], axis=2)[:, :, 0]
    top5 = np.take_along_axis(inner, order[:, :, 4:5], axis=2)[:, :, 0]
    margin12 = top1 - top2
    margin15 = top1 - top5
    stats = []
    for q in range(nq):
        counts = np.bincount(picks[q], minlength=nk).astype(np.float64)
        p = counts / nw
        pos = p[p > 0]
        entropy = float(-(pos * np.log(pos)).sum()) if len(pos) else 0.0
        winners = np.flatnonzero(counts)
        gram = cand[q] @ cand[q].T
        pair = gram[np.triu_indices(nk, 1)]
        rl = rouge_l[q]
        stats.append({
            "query": q,
            "top12_margin_mean": float(margin12[q].mean()),
            "top15_margin_mean": float(margin15[q].mean()),
            "winner_entropy": entropy,
            "n_winners": int(len(winners)),
            "modal_winner_freq": float(p.max()),
            "pairwise_semantic_mean": float(pair.mean()),
            "candidate_rougeL_std": float(rl.std()),
            "world_unanimous": bool(len(winners) == 1),
        })
    return stats


def pearson_spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"pearson": None, "spearman": None, "n": int(len(x))}
    pear = float(np.corrcoef(x, y)[0, 1])
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    spear = float(np.corrcoef(rx, ry)[0, 1])
    return {"pearson": pear, "spearman": spear, "n": int(len(x))}


# --------------------------------------------------------------------------- baselines
def public_centroid_picks(cand):
    return C28.public_centroid_picks(cand)


def public_greedy_picks(cand):
    """Public greedy candidate: index 0 is the temperature-0 public generation."""
    return np.zeros(cand.shape[0], dtype=int)


def max_expected_utility_picks(inner):
    # inner [Q, W, K], uniform prior
    return inner.mean(axis=1).argmax(axis=1)


def modal_winner_picks(picks_qw):
    nq, nw = picks_qw.shape
    out = np.zeros(nq, dtype=int)
    for q in range(nq):
        counts = np.bincount(picks_qw[q], minlength=N_CANDIDATES)
        out[q] = int(counts.argmax())
    return out


def winner_sets(picks_qw):
    sets = []
    for q in range(picks_qw.shape[0]):
        sets.append(np.flatnonzero(np.bincount(picks_qw[q], minlength=N_CANDIDATES)))
    return sets


def expected_metric_from_channel(q_sw, metric_qk):
    """q_sw: [W, K] or [Q, W, K]; metric_qk: [K] or [Q, K]. Uniform world prior."""
    q_sw = np.asarray(q_sw, dtype=np.float64)
    metric_qk = np.asarray(metric_qk, dtype=np.float64)
    if q_sw.ndim == 2:
        return float((q_sw.mean(axis=0) * metric_qk).sum())
    # [Q, W, K] x [Q, K]
    marg = q_sw.mean(axis=1)
    return (marg * metric_qk).sum(axis=1)


def channel_mutual_information(q_sw, prior=None) -> float:
    q_sw = np.asarray(q_sw, dtype=np.float64)
    nw = q_sw.shape[0]
    if prior is None:
        prior = np.full(nw, 1.0 / nw)
    qbar = prior @ q_sw
    mi = 0.0
    for s in range(nw):
        row = q_sw[s]
        mask = row > 0
        if not np.any(mask):
            continue
        mi += prior[s] * float(np.sum(row[mask] * np.log(row[mask] / np.maximum(qbar[mask], 1e-300))))
    return float(max(mi, 0.0))


def paired_bootstrap(diff, repeats=10000, seed=29008):
    return C27.paired_query_bootstrap(diff, repeats=repeats, seed=seed)


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=np.float64)
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n, dtype=np.float64)
    running = 0.0
    for i, idx in enumerate(order):
        val = min(1.0, (n - i) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def bootstrap_pvalue(diff, repeats=10000, seed=29008):
    diff = np.asarray(diff, dtype=np.float64)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(repeats, len(diff)))
    means = diff[idx].mean(axis=1)
    # two-sided
    p = float(np.mean(np.abs(means - obs) >= abs(obs))) if obs != 0 else 1.0
    # standard bootstrap p: proportion of resamples on the other side of 0
    if obs > 0:
        p = float(np.mean(means <= 0.0))
    elif obs < 0:
        p = float(np.mean(means >= 0.0))
    else:
        p = 1.0
    return max(p, 1.0 / repeats)
