"""Round 26 core: direct PAC vs finite-world Gaussian comparison.

All simulations reuse the Round 16 SAMSum development cache (MiniLM
embeddings of 32 private teachers, 32 public replacement teachers and 100
public few-shot candidates for SAMSum test indices 0-63).  No Llama text is
generated and no unseen split is opened.

The secret is one of 128 complement-paired replacement worlds that is fixed
for a whole session.  Every privacy-preserving method is calibrated to the
same session-level membership-success upper bound for each teacher slot
(prior 0.5):

* PAC methods spend a session mutual-information budget
  ``log 2 + t log t + (1-t) log(1-t)``; by the binary data-processing argument
  this bounds the Bayes membership success by ``t``.
* Gaussian baselines are calibrated with a coupling bound: for teacher ``j`` the
  64 "out" worlds are matched to the 64 "in" worlds and the membership success
  is at most the average of ``Phi(d / (2 sigma))`` over matched transcript
  distances ``d``.

``dp_mean_r17`` uses the Round 17 data-independent sensitivity
(``2 sqrt(L) * Hamming / M``).  The ``*_fw`` baselines use the actual
finite-world transcript distances, i.e. the same world-set knowledge PAC uses.
They are finite-world matched baselines, not worst-case (epsilon, delta)-DP.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import logsumexp, ndtr, ndtri

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compare_replacement_esa import (  # noqa: E402
    binary_mi_budget,
    load_cache,
    matched_dp_sigma,
    pac_step,
)

METRICS = ("rouge1", "rouge2", "rougeL")
METHODS = (
    "public_centroid",
    "nonprivate_world_esa",
    "consensus_then_public",
    "world_majority_select",
    "support_random_select",
    "dp_mean_r17",
    "dp_mean_fw",
    "dp_mean_fw_span",
    "dp_select_fw_all",
    "dp_select_fw_support",
    "pac_mean",
    "pac_select",
)
# World-independent methods (first five) reveal nothing about the realized
# world under the finite prior; the remaining methods are privacy mechanisms.
WORLD_INDEPENDENT = METHODS[:5]
PRIVATE_METHODS = METHODS[5:]
LABELS = {
    "public_centroid": "公开质心",
    "nonprivate_world_esa": "无噪声 ESA",
    "consensus_then_public": "共识后公开回退",
    "world_majority_select": "世界众数选句（与世界无关）",
    "support_random_select": "支撑内随机选句（与世界无关）",
    "dp_mean_r17": "高斯·平均嵌入（第17轮校准）",
    "dp_mean_fw": "高斯·平均嵌入（有限世界校准）",
    "dp_mean_fw_span": "高斯·平均嵌入（有限世界校准，世界差子空间）",
    "dp_select_fw_all": "高斯·先选句（有限世界校准，全坐标）",
    "dp_select_fw_support": "高斯·先选句（有限世界校准，候选支撑）",
    "pac_mean": "平均嵌入 PAC",
    "pac_select": "先选句 PAC",
}
LEGACY_NPZ_SHA256 = "68b355534535dabaa2aef6d9c7da9e1b21c33979d68b9c16c8feb18258719c58"


# --------------------------------------------------------------------------
# Cache handling
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def world_masks(m: int, worlds: int, seed: int) -> np.ndarray:
    """Copy of Round 16 ``run_esa_replacement_study.world_masks`` (no torch)."""
    rng = np.random.default_rng([seed, m, worlds])
    masks = np.zeros((worlds, m), dtype=bool)
    for i in range(0, worlds, 2):
        masks[i, rng.choice(m, size=m // 2, replace=False)] = True
        masks[i + 1] = ~masks[i]
    assert np.all(masks.sum(axis=1) == m // 2)
    assert np.all(masks.sum(axis=0) == worlds // 2)
    return masks


def rebuild_round16_cache(note_path: Path, study_root: Path, mask_seed: int = 42):
    """Rebuild the Round 17 arrays from Round 16 per-query caches.

    Returns ``(arrays, manifest)``.  Arrays are float32 like the legacy NPZ;
    the manifest binds query indices, text hashes and source-file hashes.
    """
    from rouge_score import rouge_scorer

    note = json.loads(Path(note_path).read_text(encoding="utf-8"))
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    teachers, worlds = int(note["teachers"]), int(note["worlds"])
    if int(note["mask_seed"]) != mask_seed:
        raise ValueError("cache_note mask seed differs from the requested seed.")
    masks = world_masks(teachers, worlds, mask_seed)
    private, replacement, candidates, rouge, entries = [], [], [], [], []
    for expected, item in enumerate(note["files"]):
        if int(item["query"]) != expected:
            raise ValueError(f"cache_note query order broken at {expected}.")
        emb_path = Path(study_root) / "embeddings" / item["embedding"]
        gen_path = Path(study_root) / "generated" / item["generation"]
        record = json.loads(gen_path.read_text(encoding="utf-8"))
        if int(record["query"]) != expected:
            raise ValueError(f"generation file for query {expected} has query {record['query']}.")
        with np.load(emb_path, allow_pickle=False) as cached:
            p = np.asarray(cached["private"], dtype=np.float64)
            r = np.asarray(cached["replacement"], dtype=np.float64)
            c = np.asarray(cached[note["pool"]], dtype=np.float64)
        texts = record["candidates"][note["pool"]]
        if p.shape != (teachers, 384) or r.shape != (teachers, 384):
            raise ValueError(f"query {expected}: teacher embedding shape mismatch.")
        if c.shape != (int(note["candidates"]), 384) or len(texts) != c.shape[0]:
            raise ValueError(f"query {expected}: candidate shape mismatch.")
        if len(record["private"]) != teachers or len(record["replacement"]) != teachers:
            raise ValueError(f"query {expected}: teacher text count mismatch.")
        scores = []
        for text in texts:
            s = scorer.score(record["reference"], text)
            scores.append([s[key].fmeasure for key in METRICS])
        private.append(p)
        replacement.append(r)
        candidates.append(c)
        rouge.append(scores)
        entries.append({
            "query_index": expected,
            "query_id": f"samsum_test_{expected}",
            "dialogue_sha256": sha256_text(record["dialogue"]),
            "reference_sha256": sha256_text(record["reference"]),
            "private_texts_sha256": sha256_text(json.dumps(record["private"], ensure_ascii=False)),
            "replacement_texts_sha256": sha256_text(json.dumps(record["replacement"], ensure_ascii=False)),
            "candidate_texts_sha256": sha256_text(json.dumps(texts, ensure_ascii=False)),
            "generation_file": str(gen_path),
            "generation_file_sha256": sha256_file(gen_path),
            "embedding_file": str(emb_path),
            "embedding_file_sha256": sha256_file(emb_path),
        })
    arrays = {
        "masks": masks.astype(np.uint8),
        "private": np.asarray(private, dtype=np.float32),
        "replacement": np.asarray(replacement, dtype=np.float32),
        "candidates": np.asarray(candidates, dtype=np.float32),
        "rouge": np.asarray(rouge, dtype=np.float32),
    }
    manifest = {
        "source_note": str(note_path),
        "source_note_sha256": sha256_file(Path(note_path)),
        "study_root": str(study_root),
        "encoder": note["encoder"],
        "pool": note["pool"],
        "split": note["split"],
        "queries": note["queries"],
        "teachers": teachers,
        "worlds": worlds,
        "mask_seed": mask_seed,
        "masks_sha256": hashlib.sha256(arrays["masks"].tobytes()).hexdigest(),
        "rouge": "rouge_score RougeScorer(use_stemmer=True), F-measure vs reference",
        "entries": entries,
    }
    return arrays, manifest


def compare_arrays(left: dict, right: dict) -> dict:
    out = {}
    for key in ("masks", "private", "replacement", "candidates", "rouge"):
        a = np.asarray(left[key], dtype=np.float64)
        b = np.asarray(right[key], dtype=np.float64)
        out[key] = {
            "shape_equal": a.shape == b.shape,
            "max_abs_diff": float(np.max(np.abs(a - b))) if a.shape == b.shape else None,
            "bitwise_equal": bool(a.shape == b.shape and np.array_equal(a, b)),
        }
    return out


# --------------------------------------------------------------------------
# Problem definition for one session order
# --------------------------------------------------------------------------

@dataclass
class Problem:
    query_index: np.ndarray      # [L] original query indices, in session order
    masks: np.ndarray            # [W, M] float
    means: np.ndarray            # [L, W, D]
    candidates: np.ndarray       # [L, K, D]
    rouge: np.ndarray            # [L, K, 3]
    picks: np.ndarray            # [L, W]
    public_picks: np.ndarray     # [L]
    fallback_picks: np.ndarray   # [L]
    majority_picks: np.ndarray   # [L] candidate chosen by the most worlds
    disputed: np.ndarray         # [L] bool
    span_bases: list             # per query: [D, r] orthonormal basis of world-mean differences
    supports: list               # per query: sorted candidate indices picked by some world
    sq_mean: np.ndarray          # [W, W] squared session distance of mean releases
    sq_select: np.ndarray        # [W, W] squared session distance of one-hot releases


def build_problem(cache, query_index) -> Problem:
    masks, private, replacement, candidates, rouge = cache
    q_idx = np.asarray(query_index, dtype=int)
    private, replacement = private[q_idx], replacement[q_idx]
    candidates, rouge = candidates[q_idx], rouge[q_idx]
    worlds, teachers = masks.shape
    means = (
        replacement.mean(axis=1)[:, None, :]
        + np.einsum("wm,qmd->qwd", masks, private - replacement) / teachers
    )
    picks = np.einsum("qwd,qkd->qwk", means, candidates).argmax(axis=2)
    public_picks = np.einsum("qd,qkd->qk", candidates.mean(axis=1), candidates).argmax(axis=1)
    disputed = np.any(picks != picks[:, :1], axis=1)
    fallback = np.where(disputed, public_picks, picks[:, 0])
    # World-majority choice: most frequent pick across all worlds; ties go to the
    # candidate closest to the public centroid.  Depends on the world set only.
    public_scores = np.einsum("qd,qkd->qk", candidates.mean(axis=1), candidates)
    majority = np.empty(len(q_idx), dtype=int)
    for q in range(len(q_idx)):
        counts = np.bincount(picks[q], minlength=candidates.shape[1])
        top = np.flatnonzero(counts == counts.max())
        majority[q] = top[np.argmax(public_scores[q, top])]

    span_bases, supports = [], []
    sq_mean = np.zeros((worlds, worlds))
    sq_select = np.zeros((worlds, worlds))
    for q in range(len(q_idx)):
        centered = means[q] - means[q].mean(axis=0)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        keep = s > s[0] * max(centered.shape) * np.finfo(float).eps if s[0] > 0 else np.zeros_like(s, bool)
        span_bases.append(vt[keep].T.copy())
        supports.append(np.unique(picks[q]))
        gram = means[q] @ means[q].T
        diag = np.diag(gram)
        sq_mean += np.maximum(diag[:, None] + diag[None, :] - 2 * gram, 0.0)
        sq_select += 2.0 * (picks[q][:, None] != picks[q][None, :])
    return Problem(q_idx, masks, means, candidates, rouge, picks, public_picks,
                   fallback, majority, disputed, span_bases, supports, sq_mean, sq_select)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def _matched_distances(dist: np.ndarray, masks: np.ndarray, cost_fn=None) -> np.ndarray:
    teachers = masks.shape[1]
    out_rows = []
    for j in range(teachers):
        out = np.flatnonzero(masks[:, j] == 0)
        inc = np.flatnonzero(masks[:, j] == 1)
        d = dist[np.ix_(out, inc)]
        cost = d if cost_fn is None else cost_fn(d)
        rows, cols = linear_sum_assignment(cost)
        out_rows.append(d[rows, cols])
    return np.asarray(out_rows)


def coupling_risk(matched: np.ndarray, sigma: float) -> float:
    if sigma <= 0:
        return float(np.where(matched > 0, 1.0, 0.5).mean(axis=1).max())
    return float(ndtr(matched / (2 * sigma)).mean(axis=1).max())


def finite_world_sigma(sq_dist: np.ndarray, masks: np.ndarray, target: float,
                       refine: int = 4) -> tuple[float, float]:
    """Smallest Gaussian sigma whose coupling bound meets ``target``.

    The coupling first minimizes total transcript distance; it is then
    re-optimized for the current sigma (minimizing the summed bound), which
    can only lower the bound and hence sigma.  Any coupling gives a valid
    upper bound.
    """
    dist = np.sqrt(np.maximum(sq_dist, 0.0))
    matched = _matched_distances(dist, masks)
    if matched.max() <= 0:
        return 0.0, 0.5
    sigma = None
    for _ in range(refine + 1):
        def risk(s, m=matched):
            return coupling_risk(m, s) - target
        hi = float(matched.max()) / (2 * ndtri(target)) * 2
        lo = hi * 1e-9
        if risk(lo) <= 0:
            new_sigma = lo
        else:
            new_sigma = brentq(risk, lo, hi, xtol=1e-12, rtol=1e-12)
        if sigma is not None and abs(new_sigma - sigma) <= 1e-10 * max(sigma, 1e-12):
            sigma = new_sigma
            break
        sigma = new_sigma
        s_now = sigma
        matched = _matched_distances(dist, masks, cost_fn=lambda d, s=s_now: ndtr(d / (2 * s)))
    return float(sigma), coupling_risk(matched, sigma)


def calibrate(problem: Problem, target: float) -> dict:
    L = len(problem.query_index)
    r17_sigma, r17_bound = matched_dp_sigma(problem.masks, L, target)
    mfw_sigma, mfw_bound = finite_world_sigma(problem.sq_mean, problem.masks, target)
    sfw_sigma, sfw_bound = finite_world_sigma(problem.sq_select, problem.masks, target)
    budget = binary_mi_budget(target)
    return {
        "target": target,
        "session_length": L,
        "pac_session_mi_nats": budget,
        "pac_step_nats": budget / L,
        "dp_mean_r17_sigma": float(r17_sigma),
        "dp_mean_r17_bound": float(r17_bound),
        "dp_mean_fw_sigma": mfw_sigma,
        "dp_mean_fw_bound": mfw_bound,
        "dp_select_fw_sigma": sfw_sigma,
        "dp_select_fw_bound": sfw_bound,
    }


# --------------------------------------------------------------------------
# Session simulation
# --------------------------------------------------------------------------

def _gauss_update(log_post, release, world_out, sigma):
    if sigma <= 0:
        return log_post
    log_post = log_post - 0.5 * np.sum(((release - world_out) / sigma) ** 2, axis=1)
    return log_post - logsumexp(log_post)


def simulate(problem: Problem, target: float, sessions: int, seed: int,
             keep_full: bool = False) -> dict:
    """Simulate ``sessions`` sessions; return compact per-session statistics."""
    cal = calibrate(problem, target)
    L = len(problem.query_index)
    worlds, teachers = problem.masks.shape
    K = problem.candidates.shape[1]
    D = problem.means.shape[2]
    n_methods = len(METHODS)
    priv_pos = {name: i for i, name in enumerate(PRIVATE_METHODS)}
    method_pos = {name: i for i, name in enumerate(METHODS)}

    root = np.random.SeedSequence([20261217, int(seed)])
    children = root.spawn(2 + len(PRIVATE_METHODS))
    world_rng = np.random.default_rng(children[0])
    rngs = {name: np.random.default_rng(children[1 + i]) for i, name in enumerate(PRIVATE_METHODS)}
    support_rng = np.random.default_rng(children[-1])

    onehot = np.eye(K)[problem.picks]  # [L, W, K]
    step = cal["pac_step_nats"]
    s_r17, s_mfw, s_sfw = cal["dp_mean_r17_sigma"], cal["dp_mean_fw_sigma"], cal["dp_select_fw_sigma"]
    dis = problem.disputed

    session_scores = np.zeros((sessions, n_methods, 2, 3), dtype=np.float64)
    query_sum = np.zeros((L, n_methods, 3), dtype=np.float64)
    full = np.zeros((sessions, L, n_methods, 3), dtype=np.float32) if keep_full else None
    attack_conf = np.zeros((sessions, len(PRIVATE_METHODS), teachers), dtype=np.float32)
    attack_traj = np.zeros((L, len(PRIVATE_METHODS)))
    entropy_traj = np.zeros((L, len(PRIVATE_METHODS)))
    charged = np.zeros((sessions, 2))
    true_worlds = np.zeros(sessions, dtype=int)

    masks = problem.masks
    for s in range(sessions):
        w = int(world_rng.integers(worlds))
        true_worlds[s] = w
        log_post = {name: np.full(worlds, -math.log(worlds)) for name in PRIVATE_METHODS}
        per_query = np.zeros((L, n_methods, 3))
        for q in range(L):
            m_q, c_q = problem.means[q], problem.candidates[q]
            sel = {}
            sel["public_centroid"] = problem.public_picks[q]
            sel["nonprivate_world_esa"] = problem.picks[q, w]
            sel["consensus_then_public"] = problem.fallback_picks[q]
            sel["world_majority_select"] = problem.majority_picks[q]
            sel["support_random_select"] = int(problem.supports[q][support_rng.integers(len(problem.supports[q]))])

            # Gaussian on mean embedding, Round 17 data-independent calibration.
            rel = m_q[w] + rngs["dp_mean_r17"].normal(0.0, s_r17, D)
            log_post["dp_mean_r17"] = _gauss_update(log_post["dp_mean_r17"], rel, m_q, s_r17)
            sel["dp_mean_r17"] = (c_q @ rel).argmax()

            # Gaussian on mean embedding, finite-world calibration, full space.
            rel = m_q[w] + (rngs["dp_mean_fw"].normal(0.0, s_mfw, D) if s_mfw > 0 else 0.0)
            log_post["dp_mean_fw"] = _gauss_update(log_post["dp_mean_fw"], rel, m_q, s_mfw)
            sel["dp_mean_fw"] = (c_q @ rel).argmax()

            # Same sigma, noise restricted to the world-difference span.
            basis = problem.span_bases[q]
            if basis.shape[1] and s_mfw > 0:
                z = rngs["dp_mean_fw_span"].normal(0.0, s_mfw, basis.shape[1])
                rel = m_q[w] + basis @ z
                coords = (rel - m_q) @ basis
                lp = log_post["dp_mean_fw_span"] - 0.5 * np.sum((coords / s_mfw) ** 2, axis=1)
                log_post["dp_mean_fw_span"] = lp - logsumexp(lp)
            else:
                rel = m_q[w]
            sel["dp_mean_fw_span"] = (c_q @ rel).argmax()

            # Gaussian on one-hot selection, all coordinates, every query.
            oh = onehot[q]
            rel = oh[w] + (rngs["dp_select_fw_all"].normal(0.0, s_sfw, K) if s_sfw > 0 else 0.0)
            log_post["dp_select_fw_all"] = _gauss_update(log_post["dp_select_fw_all"], rel, oh, s_sfw)
            sel["dp_select_fw_all"] = int(np.argmax(rel))

            # Same sigma, noise only on candidates some world selects.
            sup = problem.supports[q]
            if len(sup) > 1 and s_sfw > 0:
                rel_s = oh[w, sup] + rngs["dp_select_fw_support"].normal(0.0, s_sfw, len(sup))
                log_post["dp_select_fw_support"] = _gauss_update(
                    log_post["dp_select_fw_support"], rel_s, oh[:, sup], s_sfw)
                sel["dp_select_fw_support"] = int(sup[np.argmax(rel_s)])
            else:
                sel["dp_select_fw_support"] = int(problem.picks[q, w])

            rel, log_post["pac_mean"], paid_m = pac_step(m_q, log_post["pac_mean"], w, step, rngs["pac_mean"])
            sel["pac_mean"] = (c_q @ rel).argmax()
            rel, log_post["pac_select"], paid_s = pac_step(oh, log_post["pac_select"], w, step, rngs["pac_select"])
            sel["pac_select"] = int(np.argmax(rel))
            charged[s, 0] += paid_m
            charged[s, 1] += paid_s

            for name, idx in sel.items():
                per_query[q, method_pos[name]] = problem.rouge[q, idx]
            for name in PRIVATE_METHODS:
                post = np.exp(log_post[name])
                prob = post @ masks
                i = priv_pos[name]
                attack_traj[q, i] += np.maximum(prob, 1 - prob).mean()
                entropy_traj[q, i] += -np.sum(post * np.where(post > 0, np.log(np.maximum(post, 1e-300)), 0.0))

        session_scores[s, :, 0] = per_query.mean(axis=0)
        if dis.any():
            session_scores[s, :, 1] = per_query[dis].mean(axis=0)
        else:
            session_scores[s, :, 1] = np.nan
        query_sum += per_query
        if keep_full:
            full[s] = per_query
        for name in PRIVATE_METHODS:
            prob = np.exp(log_post[name]) @ masks
            attack_conf[s, priv_pos[name]] = np.maximum(prob, 1 - prob)

    result = {
        "calibration": cal,
        "session_scores": session_scores * 100,       # percent
        "query_means": query_sum / sessions * 100,    # [L, methods, 3]
        # Bayes membership confidence max(p, 1-p) per session and teacher;
        # its session mean estimates each teacher's membership success.
        "attack_conf": attack_conf,
        "attack_traj": attack_traj / sessions,
        "entropy_traj": entropy_traj / sessions,
        "charged": charged,
        "true_worlds": true_worlds,
        "query_index": problem.query_index,
        "disputed": problem.disputed,
    }
    if keep_full:
        result["full_scores"] = full * 100
    return result


def save_cell(path: Path, result: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in result.items() if k != "calibration"}
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    meta = dict(meta)
    meta["calibration"] = result["calibration"]
    meta_path = path.with_suffix(".json")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)


def load_cell(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return arrays, meta
