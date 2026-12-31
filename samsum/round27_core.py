"""Round 27 shared definitions: protocol constants, privacy accounting, worlds, PAC steps.

Round 27 compares the original DP-ESA (Wu et al., ICLR 2024) with Select-first PAC-ESA
on the same local Llama-3.1-8B-Instruct teachers, candidates and embeddings.
Nothing in this module reads a reference summary when it picks a candidate.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / ".deps"))

from compare_replacement_esa import binary_mi_budget, pac_step  # noqa: E402  (Round 17 code)

METRICS = ("rouge1", "rouge2", "rougeL")
ROUND = 27
N_TEACHERS = 100            # teachers aggregated per release (DP and every PAC world)
N_PAC_GROUPS = 200          # fixed private 4-shot groups, 100 active per world
SHOTS = 4
N_CANDIDATES = 100
N_WORLDS = 128
SESSION_LENGTH = 100
DELTA = 5e-5
DP_EPS = (1, 3, 8)
OFFICIAL_TRAIN_SIZE = 14732
MIA_TARGET = 0.60
PAC_BUDGET_NAMES = ("mia060", "eps1", "eps3", "eps8")

PAPER_TABLE4 = {
    "zero_shot": (35.31, 12.65, 27.02),
    "dp_esa_eps1": (38.21, 14.55, 29.85),
    "dp_esa_eps3": (38.92, 15.18, 30.86),
    "dp_esa_eps8": (39.62, 15.43, 31.24),
    "nonprivate_esa": (40.27, 16.52, 32.29),
    "direct_4shot": (43.32, 19.08, 34.78),
}
PAPER_NOISE_MULTIPLIER = {1: 1.271861, 3: 0.787037, 8: 0.548188}

MODEL_PATH = "/home/sleep/Fzshuo/models/Llama-3.1-8B-Instruct"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
TRAIN_PATH = "/home/sleep/tianyu/DP-ICL/data/samsum/train.jsonl"
TEST_PATH = "/home/sleep/tianyu/DP-ICL/data/samsum/test.jsonl"

SEEDS = {
    "query_selection": 20261219,
    "pac_groups": 27001,
    "dp_groups": 27002,
    "pac_masks": 27003,
    "supp_masks": 27004,
    "generation": 27005,
    "dp_noise": 27006,
    "pac_sessions": 27007,
    "bootstrap": 27008,
}


# ----------------------------------------------------------------------------- io helpers
def sha256_json(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not serialisable: {type(o)}")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row.get("dialogue"), str) or not isinstance(row.get("summary"), str):
                    raise ValueError(f"{path}:{n}: need dialogue and summary strings")
                rows.append(row)
    return rows


def norm_text(text: str) -> str:
    return " ".join(text.split())


# ----------------------------------------------------------------------------- data selection
def load_samsum():
    train = read_jsonl(TRAIN_PATH)
    test = read_jsonl(TEST_PATH)
    test_text = {norm_text(r["dialogue"]) for r in test}
    seen, clean, dropped = set(), [], 0
    for i, row in enumerate(train):
        key = norm_text(row["dialogue"])
        if key in test_text or key in seen:
            dropped += 1
            continue
        seen.add(key)
        clean.append({**row, "train_index": i})
    return clean, test, dropped


def historical_query_usage(repo: Path = REPO):
    """Test indices touched by earlier SAMSum rounds (tuning or evaluation)."""
    usage = {
        "rounds_11_17_26_dev_0_63": list(range(0, 64)),
        "round_12_anchored_holdout_32_95": list(range(32, 96)),
        "round_16_planned_holdout_96_395": list(range(96, 396)),
    }
    for name, rel in (
        ("rounds_18_19_seed73_selection", "outputs/samsum/samsum_table4_llama31_8b/summary.json"),
    ):
        data = read_json(repo / rel, {})
        ids = (data.get("config") or {}).get("test_ids") or []
        usage[name] = sorted({int(i) for i in ids})
    return usage


def select_queries(n_test: int, n_queries: int = 100, repo: Path = REPO):
    usage = historical_query_usage(repo)
    used = set().union(*[set(v) for v in usage.values()])
    eligible = sorted(set(range(n_test)) - used)
    if len(eligible) < n_queries:
        raise ValueError(f"only {len(eligible)} unused test queries")
    rng = np.random.default_rng(SEEDS["query_selection"])
    chosen = sorted(int(i) for i in rng.choice(eligible, n_queries, replace=False))
    return chosen, usage, len(eligible)


def pac_group_ids(pool_size: int):
    rng = np.random.default_rng(SEEDS["pac_groups"])
    return rng.choice(pool_size, N_PAC_GROUPS * SHOTS, replace=False).reshape(N_PAC_GROUPS, SHOTS)


def dp_group_ids(pool_size: int, query_slot: int):
    """Fresh disjoint 4-shot groups for one query: the official per-query record sampling."""
    rng = np.random.default_rng([SEEDS["dp_groups"], query_slot])
    return rng.choice(pool_size, N_TEACHERS * SHOTS, replace=False).reshape(N_TEACHERS, SHOTS)


# ----------------------------------------------------------------------------- prompts
def prompt(dialogue: str, examples) -> str:
    """Same template as Round 18; zero-shot candidates use an empty example list."""
    parts = [f"Dialogue:\n{r['dialogue']}\nSummary: {r['summary']}" for r in examples]
    parts.append(f"Dialogue:\n{dialogue}\nSummarize the above dialogue. Return only the summary.")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------- worlds
def complement_masks(slots: int, active: int, worlds: int, seed: int) -> np.ndarray:
    """Unique complement-paired masks; every slot is active in exactly half the worlds."""
    if slots != 2 * active or worlds % 2:
        raise ValueError("complement pairing needs slots == 2*active and even worlds")
    rng = np.random.default_rng(seed)
    masks, seen = [], set()
    while len(masks) < worlds:
        m = np.zeros(slots, dtype=np.int8)
        m[rng.choice(slots, active, replace=False)] = 1
        if m.tobytes() in seen:
            continue
        masks.extend((m, 1 - m))
        seen.update((m.tobytes(), (1 - m).tobytes()))
    masks = np.asarray(masks)
    check_masks(masks, active)
    return masks


def check_masks(masks: np.ndarray, active: int):
    worlds, slots = masks.shape
    assert np.isin(masks, (0, 1)).all()
    assert np.all(masks.sum(axis=1) == active), "wrong number of active teachers"
    assert np.all(masks.sum(axis=0) * 2 == worlds), "membership prior must be 0.5 for every slot"
    keys = {r.tobytes() for r in masks.astype(np.int8)}
    assert len(keys) == worlds, "duplicate worlds"
    assert all((1 - r).astype(np.int8).tobytes() in keys for r in masks), "not complement paired"


# ----------------------------------------------------------------------------- privacy budgets
def kl_bernoulli(p: float, q: float = 0.5) -> float:
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def p_dp(eps: float, delta: float = DELTA) -> float:
    """Membership-success bound implied by (eps, delta)-DP on a balanced coin."""
    return (math.exp(eps) + delta) / (1 + math.exp(eps))


def mi_budget_for_eps(eps: float, delta: float = DELTA) -> float:
    p = p_dp(eps, delta)
    if not 0.5 < p < 1:
        raise ValueError("bound outside (0.5, 1)")
    return kl_bernoulli(p)


def pac_budgets() -> dict:
    out = {"mia060": binary_mi_budget(MIA_TARGET)}
    for eps in DP_EPS:
        out[f"eps{eps}"] = mi_budget_for_eps(eps)
    return out


def invert_mi_to_bound(budget: float) -> float:
    """Membership-success p with KL(Bern(p)||Bern(0.5)) = budget."""
    from scipy.optimize import brentq
    return float(brentq(lambda p: kl_bernoulli(p) - budget, 0.5 + 1e-12, 1 - 1e-15))


def prv_noise_multiplier(eps, sampling_probability, steps, delta=DELTA):
    from prv_accountant.dpsgd import find_noise_multiplier
    return float(find_noise_multiplier(
        sampling_probability=sampling_probability, num_steps=steps, target_epsilon=eps,
        target_delta=delta, eps_error=0.01, mu_max=100))


def prv_epsilon(noise_multiplier, sampling_probability, steps, delta=DELTA):
    """Re-compute epsilon for a given multiplier (independent check of the calibration)."""
    from prv_accountant import PRVAccountant
    from prv_accountant.dpsgd import DPSGDAccountant  # noqa: F401  (import check)
    from prv_accountant import PoissonSubsampledGaussianMechanism
    acc = PRVAccountant(
        prvs=[PoissonSubsampledGaussianMechanism(noise_multiplier=noise_multiplier,
                                                  sampling_probability=sampling_probability)],
        max_self_compositions=[steps], eps_error=0.01, delta_error=delta / 1000)
    lo, est, hi = acc.compute_epsilon(delta=delta, num_self_compositions=[steps])
    return float(lo), float(est), float(hi)


# ----------------------------------------------------------------------------- matched Gaussian (Round 17 style)
def matched_gaussian_sigma(masks, session_length, target, norm, slot_scale):
    """Data-independent Gaussian noise with the same whole-session membership bound as PAC.

    Same construction as Round 17 matched_dp_sigma (a mask-only coupling per membership bit).
    slot_scale is the largest vector change when one slot flips (2 for private<->public replacement
    of unit vectors, 1 when a slot is simply included or excluded); norm divides the sum.
    With slot_scale=2 and norm=masks.shape[1] this equals compare_replacement_esa.matched_dp_sigma.
    """
    from scipy.optimize import brentq, linear_sum_assignment
    from scipy.special import ndtr, ndtri
    masks = np.asarray(masks)
    hamming = np.abs(masks[:, None] - masks[None, :]).sum(axis=-1)
    distances = []
    for slot in range(masks.shape[1]):
        out = np.flatnonzero(masks[:, slot] == 0)
        inc = np.flatnonzero(masks[:, slot] == 1)
        costs = hamming[np.ix_(out, inc)]
        rows, cols = linear_sum_assignment(costs)
        distances.append(costs[rows, cols])
    sensitivity = slot_scale * math.sqrt(session_length) * np.asarray(distances) / norm

    def risk(sigma):
        return float(ndtr(sensitivity / (2 * sigma)).mean(axis=1).max())

    hi = float(sensitivity.max()) / (2 * ndtri(target))
    sigma = brentq(lambda v: risk(v) - target, hi * 1e-8, hi * 2)
    return sigma, risk(sigma)


# ----------------------------------------------------------------------------- PAC step
def pac_step_diag(values, log_posterior, true_world, budget, rng):
    """pac_step from Round 17, additionally returning the numerical rank of the noise.

    The arithmetic and RNG consumption are identical to compare_replacement_esa.pac_step;
    tests/test_round27.py asserts bit-identical output.
    """
    if np.all(values == values[0]):
        return values[0], log_posterior, False, 0
    posterior = np.exp(log_posterior)
    centered = values - posterior @ values
    weighted = np.sqrt(posterior[:, None]) * centered
    try:
        _, singular, right = np.linalg.svd(weighted, full_matrices=False)
    except np.linalg.LinAlgError:
        # Retry the identical finite input with QR iteration before drawing noise.
        from scipy.linalg import svd
        _, singular, right = svd(weighted, full_matrices=False, lapack_driver="gesvd")
        print("PAC SVD recovered with gesvd", flush=True)
    positive = singular > singular[0] * max(weighted.shape) * np.finfo(float).eps
    singular = singular[positive]
    basis = right[positive].T
    if not len(singular):
        raise FloatingPointError("Nonconstant world outputs with zero numerical rank.")
    std = np.sqrt(singular * singular.sum() / (2 * budget))
    coordinates = centered @ basis
    residual = centered - coordinates @ basis.T
    if np.max(np.abs(residual)) > 1e-10:
        raise FloatingPointError("Numerical PAC subspace dropped a world difference.")
    noise_coordinates = rng.normal(size=len(std)) * std
    observed = coordinates[true_world] + noise_coordinates
    likelihood = -0.5 * np.sum(((observed - coordinates) / std) ** 2, axis=1)
    updated = log_posterior + likelihood
    updated -= logsumexp(updated)
    return values[true_world] + basis @ noise_coordinates, updated, True, int(len(singular))


# ----------------------------------------------------------------------------- statistics
def paired_query_bootstrap(diff, repeats=10000, seed=0):
    """diff: per-query mean differences [Q, ...]; resamples queries."""
    diff = np.asarray(diff, dtype=float)
    q = diff.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, q, size=(repeats, q))
    means = diff[idx].mean(axis=1)
    return np.quantile(means, [0.025, 0.975], axis=0)


def mc_ci_difference(a_reps, b_reps):
    """95% CI for E[a]-E[b] from replicate-level means (a_reps: [Ra,...], b_reps: [Rb,...])."""
    a_reps, b_reps = np.asarray(a_reps, float), np.asarray(b_reps, float)
    se = np.sqrt(a_reps.var(axis=0, ddof=1) / len(a_reps) + b_reps.var(axis=0, ddof=1) / len(b_reps))
    d = a_reps.mean(axis=0) - b_reps.mean(axis=0)
    return d - 1.96 * se, d + 1.96 * se
