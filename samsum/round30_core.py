"""Round 30 cache loading, metrics, budget accounting, and two-sided statistics.

Existing-set exploratory study. Candidate selection never reads a reference summary.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / ".deps"))

import round28_core as C28  # noqa: E402
import round29_core as C29  # noqa: E402

ROUND = 30
N_CANDIDATES = 100
N_WORLDS = 128
SESSION_LENGTH = 100
CONFIG_PATH = REPO / "configs" / "round30" / "config_round30.json"
R29_OUT = REPO / "outputs" / "samsum" / "round29"


def load_config(path=None) -> dict:
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))


def out_dir(cfg=None) -> Path:
    cfg = cfg or load_config()
    p = REPO / cfg["out"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def log(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def json_safe(o):
    return C29.json_safe(o)


def write_json(path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def git_commit() -> str:
    return C29.git_commit()


def mi_budget_for_bound(t: float) -> float:
    return C29.mi_budget_for_bound(t)


def load_experiment():
    data = C29.load_main_cache()
    util = C29.utility_tensors(data["worlds"], data["cand"])
    data["same_text"] = C29.text_agreement_matrix(data["cands"])
    data["util"] = util
    data["disagree"] = np.any(util["picks_inner"] != util["picks_inner"][:, :1], axis=1)
    data["onehot"] = data["worlds"]["onehot"]
    data["picks"] = util["picks_inner"]
    data["inner"] = util["inner"]
    # public semantic kernels
    cand = data["cand"]
    kernels = np.einsum("qkd,qld->qkl", cand, cand)
    data["kernel"] = kernels
    return data


def normalize_log_posterior(log_posterior: np.ndarray) -> np.ndarray:
    log_posterior = np.asarray(log_posterior, dtype=np.float64)
    log_posterior = log_posterior - logsumexp(log_posterior)
    return log_posterior


def posterior_from_log(log_posterior: np.ndarray) -> np.ndarray:
    log_posterior = normalize_log_posterior(log_posterior)
    post = np.exp(log_posterior)
    post = post / post.sum()
    return post


def winner_distribution(posterior: np.ndarray, picks_w: np.ndarray) -> np.ndarray:
    """q(j) = sum_s p(s) 1[j(s)=j]. picks_w: [W]."""
    q = np.zeros(N_CANDIDATES, dtype=np.float64)
    np.add.at(q, picks_w, posterior)
    total = q.sum()
    if total <= 0:
        q[:] = 1.0 / N_CANDIDATES
    else:
        q /= total
    return q


def map_from_q(q: np.ndarray) -> int:
    return int(np.argmax(q))


def exact_text_aggregate(q: np.ndarray, texts) -> int:
    """Sum posterior mass over identical candidate texts, then return the lowest index in the winning text group."""
    mass = {}
    members = {}
    for j, text in enumerate(texts):
        mass[text] = mass.get(text, 0.0) + float(q[j])
        members.setdefault(text, []).append(j)
    best_text = max(mass, key=lambda t: (mass[t], -min(members[t])))
    return int(min(members[best_text]))


def semantic_mbr(q: np.ndarray, kernel: np.ndarray, allowed=None) -> int:
    scores = kernel @ q
    if allowed is not None:
        mask = np.full(len(scores), -np.inf)
        mask[np.asarray(allowed, dtype=int)] = 0.0
        scores = scores + mask
    return int(np.argmax(scores))


def expected_esa_utility(posterior: np.ndarray, scores_wk: np.ndarray) -> int:
    """scores_wk: [W, K] = <m(s), c_j>. Uses posterior only."""
    util = posterior @ scores_wk
    return int(np.argmax(util))


def hybrid_decode(q: np.ndarray, kernel: np.ndarray, lam: float) -> int:
    semantic = kernel @ q
    # scale semantic scores to a comparable range without using references
    score = lam * q + (1.0 - lam) * semantic
    return int(np.argmax(score))


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q[mask], 1e-300))))


def allocate_budgets(picks_qw: np.ndarray, total_budget: float, mode: str, alpha: float = 1.0) -> np.ndarray:
    """Budget allocation from the initial prior only. picks_qw: [Q, W]."""
    nq = picks_qw.shape[0]
    budgets = np.zeros(nq, dtype=np.float64)
    unanimous = np.all(picks_qw == picks_qw[:, :1], axis=1)
    if mode == "uniform":
        budgets[:] = total_budget / nq
        return budgets
    if mode == "active_uniform":
        n_active = int((~unanimous).sum())
        if n_active == 0:
            return budgets
        budgets[~unanimous] = total_budget / n_active
        return budgets
    if mode == "entropy":
        weights = np.zeros(nq, dtype=np.float64)
        for q in range(nq):
            counts = np.bincount(picks_qw[q], minlength=N_CANDIDATES).astype(np.float64)
            p = counts / counts.sum()
            h = entropy(p)
            weights[q] = 0.0 if h <= 0 else h ** alpha
        if weights.sum() <= 0:
            return budgets
        budgets = total_budget * weights / weights.sum()
        return budgets
    raise ValueError(mode)


def two_sided_bootstrap_pvalue(diff, repeats=10000, seed=30008) -> float:
    """Two-sided paired bootstrap p-value using the centered bootstrap distribution."""
    diff = np.asarray(diff, dtype=np.float64)
    if diff.size == 0:
        return 1.0
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(repeats, len(diff)))
    means = diff[idx].mean(axis=1)
    centered = means - obs
    p = float(np.mean(np.abs(centered) >= abs(obs) - 1e-15))
    return max(p, 1.0 / repeats)


def paired_bootstrap_ci(diff, repeats=10000, seed=30008):
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(repeats, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def holm_adjust(pvals):
    return C29.holm_adjust(pvals)


def query_metrics_for_picks(picks_q, world, data, nq=None):
    """Metrics for one session pick vector against the true world."""
    nq = nq or len(picks_q)
    picks_q = np.asarray(picks_q[:nq], dtype=int)
    q = np.arange(nq)
    true = data["picks"][:nq, world]
    rouge = data["rouge"][:nq][q, picks_q]
    inner = data["inner"][:nq, world, :]
    regret = inner[q, true] - inner[q, picks_q]
    span = inner.max(axis=1) - inner.min(axis=1)
    nregret = np.where(span > 1e-12, regret / span, 0.0)
    sem = np.einsum("qd,qd->q", data["cand"][:nq][q, true], data["cand"][:nq][q, picks_q])
    # semantic loss = 1 - cosine, candidates are unit-normalized
    sem_loss = 1.0 - sem
    fid = (picks_q == true).astype(np.float64)
    tfid = data["same_text"][:nq][q, picks_q, true].astype(np.float64)
    winners = []
    escape = np.zeros(nq, dtype=np.float64)
    for i in range(nq):
        wset = set(int(x) for x in np.unique(data["picks"][i]))
        escape[i] = 0.0 if int(picks_q[i]) in wset else 1.0
    return {
        "rouge1": rouge[:, 0],
        "rouge2": rouge[:, 1],
        "rougeL": rouge[:, 2],
        "fidelity": fid,
        "text_fidelity": tfid,
        "semantic_fidelity": sem,
        "semantic_loss": sem_loss,
        "regret": regret,
        "norm_regret": nregret,
        "escape": escape,
    }
