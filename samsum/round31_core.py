"""Round 31 shared loading, metrics, and corrected statistics.

Does not modify Round 30 files. Candidate selection never reads a reference.
"""
from __future__ import annotations

import json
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

import round29_core as C29  # noqa: E402
import round30_core as C30  # noqa: E402

N_CANDIDATES = 100
N_WORLDS = 128
CONFIG_PATH = REPO / "configs" / "round31" / "config_round31.json"


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def out_dir(cfg=None):
    cfg = cfg or load_config()
    p = REPO / cfg["out"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(C29.json_safe(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def git_commit():
    return C29.git_commit()


def mi_budget_for_bound(t):
    return C29.mi_budget_for_bound(t)


def load_experiment():
    return C30.load_experiment()


def two_sided_bootstrap_pvalue(diff, repeats=10000, seed=31008):
    return C30.two_sided_bootstrap_pvalue(diff, repeats=repeats, seed=seed)


def paired_bootstrap_ci(diff, repeats=10000, seed=31008):
    return C30.paired_bootstrap_ci(diff, repeats=repeats, seed=seed)


def holm_adjust(pvals):
    return C30.holm_adjust(pvals)


def query_metrics(picks_q, world, data, query_ids=None):
    picks_q = np.asarray(picks_q, dtype=int)
    if query_ids is None:
        query_ids = np.arange(len(picks_q))
    query_ids = np.asarray(query_ids, dtype=int)
    true = data["picks"][query_ids, world]
    rouge = data["rouge"][query_ids, picks_q]
    inner = data["inner"][query_ids, world, :]
    regret = inner[np.arange(len(query_ids)), true] - inner[np.arange(len(query_ids)), picks_q]
    sem = np.einsum("qd,qd->q", data["cand"][query_ids, true], data["cand"][query_ids, picks_q])
    fid = (picks_q == true).astype(np.float64)
    tfid = data["same_text"][query_ids, picks_q, true].astype(np.float64)
    return {
        "rouge1": rouge[:, 0],
        "rouge2": rouge[:, 1],
        "rougeL": rouge[:, 2],
        "fidelity": fid,
        "text_fidelity": tfid,
        "semantic_fidelity": sem,
        "regret": regret,
    }


def classify_change(history_pick, full_pick, true_pick, history_text, full_text, true_text, sem_changed):
    changed = history_pick != full_pick
    hist_ok = history_pick == true_pick
    full_ok = full_pick == true_pick
    return {
        "id_change": float(changed),
        "text_change": float(history_text != full_text),
        "semantic_change": float(sem_changed),
        "correct_to_correct": float(changed and hist_ok and full_ok),
        "correct_to_wrong": float(changed and hist_ok and not full_ok),
        "wrong_to_correct": float(changed and (not hist_ok) and full_ok),
        "wrong_to_wrong": float(changed and (not hist_ok) and (not full_ok)),
    }


def winner_stats(picks_w):
    counts = np.bincount(picks_w, minlength=N_CANDIDATES).astype(np.float64)
    p = counts / counts.sum()
    order = np.argsort(-p)
    pos = p[p > 0]
    entropy = float(-(pos * np.log(pos)).sum()) if len(pos) else 0.0
    return {
        "winner_count": int(np.sum(counts > 0)),
        "p_max": float(p[order[0]]),
        "entropy": entropy,
        "margin": float(p[order[0]] - p[order[1]]),
        "modal": int(order[0]),
    }
