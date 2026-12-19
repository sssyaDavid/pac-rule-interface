"""Round 27 evaluation: original DP-ESA vs Select-first PAC-ESA on shared cached arrays.

No LLM call happens here. Teacher embeddings, the 100 public candidates and every ROUGE score
come from round27_generate.py, so every privacy budget reuses the same cached outputs.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import round27_core as C  # noqa: E402

METHOD_IDS = ("select", "mean", "gauss")
G = {}          # worker-shared state (inherited through fork)


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- loading
def load_arrays(out: Path):
    plan = C.read_json(out / "generation_plan.json")
    nq = len(plan["query_indices"])
    keys = ("cand_emb", "pac_emb", "dp_emb", "empty") + tuple(
        f"{g}_rouge_{v}" for g in ("cand", "pac", "dp") for v in ("plain", "stem"))
    store = {k: [] for k in keys}
    hashes = []
    for slot in range(nq):
        with np.load(out / "arrays" / f"{slot:04d}.npz") as z:
            for k in keys:
                store[k].append(z[k])
        rec = C.read_json(out / "text_cache" / f"{slot:04d}.json")
        hashes.append(rec["candidate_sha256"])
    arrays = {k: np.stack(v) for k, v in store.items()}
    return plan, arrays, hashes


def picks_to_scores(picks, rouge):
    """picks [..., Q] indices into rouge [Q, K, 3] -> scores [..., Q, 3]."""
    q = np.arange(rouge.shape[0])
    return rouge[q, picks]


# ----------------------------------------------------------------------------- PAC worlds
def build_settings(A, plan):
    cand, pac = A["cand_emb"], A["pac_emb"]
    nq = cand.shape[0]
    main_masks = C.complement_masks(C.N_PAC_GROUPS, C.N_TEACHERS, C.N_WORLDS, C.SEEDS["pac_masks"])
    supp_masks = C.complement_masks(C.N_TEACHERS, C.N_TEACHERS // 2, C.N_WORLDS, C.SEEDS["supp_masks"])
    m = main_masks.astype(np.float64)
    means_main = np.einsum("wj,qjd->qwd", m, pac) / C.N_TEACHERS
    s = supp_masks.astype(np.float64)
    priv, pub = pac[:, :C.N_TEACHERS], pac[:, C.N_TEACHERS:]
    means_supp = (np.einsum("wj,qjd->qwd", s, priv) + np.einsum("wj,qjd->qwd", 1 - s, pub)) / C.N_TEACHERS
    settings = {}
    for name, masks, means in (("main", main_masks, means_main), ("supp", supp_masks, means_supp)):
        picks = np.einsum("qwd,qkd->qwk", means, cand).argmax(axis=2)           # [Q, W]
        onehot = np.eye(C.N_CANDIDATES)[picks]                                   # [Q, W, K]
        disagree = np.any(picks != picks[:, :1], axis=1)
        settings[name] = {"masks": masks, "means": means, "picks": picks, "onehot": onehot,
                          "disagree": disagree}
    return settings


# ----------------------------------------------------------------------------- PAC sessions
def run_session(task):
    setting_name, s = task
    st = G["settings"][setting_name]
    cand = G["cand"]
    budgets = G["budgets"]
    nq, nw = st["picks"].shape
    rng0 = np.random.default_rng([C.SEEDS["pac_sessions"], s])
    world = int(rng0.integers(nw))
    order = rng0.permutation(nq)
    nb = len(budgets)
    nm = len(METHOD_IDS)
    picks = np.zeros((nb, nm, nq), dtype=np.int16)
    charged = np.zeros((nb, nm, nq), dtype=np.int8)
    rank = np.zeros((nb, nm, nq), dtype=np.int16)
    norm_err = np.zeros((nb, nm))
    attack = np.zeros((nb, nm))
    confidence = np.zeros((nb, nm))
    masks = st["masks"]
    for bi, (bname, budget) in enumerate(budgets.items()):
        step = budget / nq
        for mi, method in enumerate(METHOD_IDS):
            rng = np.random.default_rng([C.SEEDS["pac_sessions"], s, 1 + (setting_name == "supp"), bi, mi])
            log_post = np.full(nw, -math.log(nw))
            sigma = G["sigmas"][setting_name][bname] if method == "gauss" else None
            for q in order:
                if method == "gauss":
                    # Round 17 matched Gaussian ESA: noise on the mean embedding, data independent
                    release = st["means"][q, world] + rng.normal(0.0, sigma, st["means"].shape[2])
                    log_post = log_post - 0.5 * np.sum(((release - st["means"][q]) / sigma) ** 2, axis=1)
                    log_post = log_post - np.logaddexp.reduce(log_post)
                    picks[bi, mi, q] = (cand[q] @ release).argmax()
                    charged[bi, mi, q] = 1
                    continue
                values = st["onehot"][q] if method == "select" else st["means"][q]
                release, log_post, paid, r = C.pac_step_diag(values, log_post, world, step, rng)
                picks[bi, mi, q] = release.argmax() if method == "select" else (cand[q] @ release).argmax()
                charged[bi, mi, q] = paid
                rank[bi, mi, q] = r
            norm_err[bi, mi] = abs(float(np.log(np.exp(log_post).sum())))
            p = np.exp(log_post) @ masks
            guess_ok = np.where(np.abs(p - 0.5) < 1e-12, 0.5, (p > 0.5) == masks[world].astype(bool))
            attack[bi, mi] = guess_ok.mean()
            confidence[bi, mi] = np.maximum(p, 1 - p).mean()
    return {"setting": setting_name, "session": s, "world": world, "picks": picks, "charged": charged,
            "rank": rank, "norm_err": norm_err, "attack": attack, "confidence": confidence,
            "order_hash": int(order[:8].sum())}


def run_pac(A, settings, n_sessions, workers):
    budgets = C.pac_budgets()
    sigmas, bounds = {}, {}
    nq = A["cand_emb"].shape[0]
    for name, st in settings.items():
        scale = 1.0 if name == "main" else 2.0
        sigmas[name], bounds[name] = {}, {}
        for bname, budget in budgets.items():
            target = C.invert_mi_to_bound(budget)
            sigmas[name][bname], bounds[name][bname] = C.matched_gaussian_sigma(
                st["masks"], nq, target, C.N_TEACHERS, scale)
    G.update(settings=settings, cand=A["cand_emb"], budgets=budgets, sigmas=sigmas)
    G["gauss_bounds"] = bounds
    tasks = [(name, s) for name in settings for s in range(n_sessions)]
    results = {name: [None] * n_sessions for name in settings}
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for k, res in enumerate(pool.imap_unordered(run_session, tasks, chunksize=2), 1):
            results[res["setting"]][res["session"]] = res
            if k % 200 == 0 or k == len(tasks):
                log(f"PAC sessions {k}/{len(tasks)} ({time.time() - t0:.0f}s)")
    return results, sigmas, bounds


# ----------------------------------------------------------------------------- DP
def run_dp(A, plan, reps):
    n_pool = plan["train_rows_after_dedup"]
    nq, _, dim = A["cand_emb"].shape
    q_rate = C.N_TEACHERS * C.SHOTS / n_pool
    acct = {"private_dataset_size": n_pool, "sampling_probability": q_rate,
            "official_dataset_size": C.OFFICIAL_TRAIN_SIZE,
            "official_sampling_probability": C.N_TEACHERS * C.SHOTS / C.OFFICIAL_TRAIN_SIZE,
            "num_steps": nq, "delta": C.DELTA, "eps_error": 0.01, "mu_max": 100, "settings": {}}
    picks, nonprivate = {}, None
    sums = A["dp_emb"].sum(axis=1)                                   # [Q, d]
    cand = A["cand_emb"]
    nonprivate = np.stack([(cand[q] @ (sums[q] / C.N_TEACHERS)).argmax() for q in range(nq)])
    for eps in C.DP_EPS:
        sigma = C.prv_noise_multiplier(eps, q_rate, nq)
        sigma_official_n = C.prv_noise_multiplier(eps, acct["official_sampling_probability"], nq)
        lo, est, hi = C.prv_epsilon(sigma, q_rate, nq)
        acct["settings"][f"eps{eps}"] = {
            "target_epsilon": eps, "noise_multiplier": sigma,
            "effective_noise_std_on_embedding_sum": sigma,          # sensitivity 1 (unit-norm embeddings)
            "effective_noise_std_on_mean_embedding": sigma / C.N_TEACHERS,
            "noise_multiplier_with_official_N_14732": sigma_official_n,
            "noise_multiplier_in_notebook": C.PAPER_NOISE_MULTIPLIER[eps],
            "prv_recomputed_epsilon_lower_estimate_upper": [lo, est, hi],
            "p_membership_bound_reference": C.p_dp(eps),
            "mi_budget_reference_nats": C.mi_budget_for_eps(eps),
        }
        out = np.zeros((reps, nq), dtype=np.int16)
        for q in range(nq):
            rng = np.random.default_rng([C.SEEDS["dp_noise"], eps, q])
            noisy = (sums[q][None, :] + rng.normal(0.0, sigma, size=(reps, dim))) / C.N_TEACHERS
            out[:, q] = (noisy @ cand[q].T).argmax(axis=1)
        picks[f"eps{eps}"] = out
    return acct, picks, nonprivate


# ----------------------------------------------------------------------------- scoring helpers
def pack_method(per_query_by_rep):
    """per_query_by_rep: [R, Q, 3] or [Q, 3] (deterministic)."""
    x = np.asarray(per_query_by_rep, dtype=float)
    if x.ndim == 2:
        x = x[None]
    return x


def summarise(x, seed):
    """x [R,Q,3] scores in [0,1] -> stats in points (0-100)."""
    x = 100 * x
    per_query = x.mean(axis=0)                  # [Q,3]
    rep_means = x.mean(axis=1)                  # [R,3]
    mean = per_query.mean(axis=0)
    sd = rep_means.std(axis=0, ddof=1) if len(x) > 1 else np.zeros(3)
    mc = 1.96 * sd / math.sqrt(len(x)) if len(x) > 1 else np.zeros(3)
    qlo, qhi = C.paired_query_bootstrap(per_query, repeats=10000, seed=seed)
    return {"mean": mean, "sd_over_repeats": sd, "n_repeats": len(x), "mc_halfwidth95": mc,
            "query_ci95": [qlo, qhi], "per_query": per_query, "rep_means": rep_means}


def compare(a, b, seed):
    """Paired comparison a - b on identical queries; a/b are packed arrays [R,Q,3] in [0,1]."""
    da = 100 * a.mean(axis=0) - 100 * b.mean(axis=0)            # [Q,3]
    mean = da.mean(axis=0)
    qlo, qhi = C.paired_query_bootstrap(da, repeats=10000, seed=seed)
    ra, rb = 100 * a.mean(axis=1), 100 * b.mean(axis=1)          # [R,3]
    va = ra.var(axis=0, ddof=1) / len(ra) if len(ra) > 1 else np.zeros(3)
    vb = rb.var(axis=0, ddof=1) / len(rb) if len(rb) > 1 else np.zeros(3)
    se = np.sqrt(va + vb)
    base = 100 * b.mean(axis=(0, 1))
    rel = [None if base[j] == 0 else float(100 * mean[j] / base[j]) for j in range(3)]
    return {"delta": mean, "relative_pct": rel,
            "query_ci95": [qlo, qhi], "mc_ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "queries_a_better": [int((da[:, j] > 1e-12).sum()) for j in range(3)],
            "queries_b_better": [int((da[:, j] < -1e-12).sum()) for j in range(3)]}


def evaluate(args):
    out = Path(args.out)
    t_start = time.time()
    plan, A, hashes = load_arrays(out)
    nq = A["cand_emb"].shape[0]
    if len(set(hashes)) != nq:
        log("note: some queries share an identical candidate hash")
    cand_hash_all = C.sha256_json(hashes)
    settings = build_settings(A, plan)
    budgets = C.pac_budgets()
    log(f"{nq} queries; budgets {({k: round(v, 6) for k, v in budgets.items()})}")

    acct, dp_picks, dp_nonprivate = run_dp(A, plan, args.dp_reps)
    log("DP calibrated and simulated")
    pac, gauss_sigmas, gauss_bounds = run_pac(A, settings, args.pac_sessions, args.workers)

    variants = {"plain": "primary (rouge_score, no stemmer; HF evaluate default)",
                "stem": "supplementary (rouge_score, Porter stemmer; Round 17 setting)"}
    all_results, comparisons, per_query_rows = {}, [], []
    extras = {"pac": {}, "dp": {}}

    # -------- pac bookkeeping independent of ROUGE variant
    sess = {name: pac[name] for name in settings}
    for name, st in settings.items():
        res = sess[name]
        extras["pac"][name] = {
            "n_sessions": len(res),
            "world_disagreement_rate": float(st["disagree"].mean()),
            "disagreeing_queries": int(st["disagree"].sum()),
            "teachers_aggregated_per_world": C.N_TEACHERS,
            "private_teachers_per_world": int(st["masks"].sum(axis=1)[0]),
            "public_replacement_teachers_per_world": C.N_TEACHERS - int(st["masks"].sum(axis=1)[0]),
            "mask_slots": int(st["masks"].shape[1]),
            "session_seeds": [[C.SEEDS["pac_sessions"], r["session"]] for r in res][:5] + ["..."],
            "true_worlds": [r["world"] for r in res],
            "per_budget": {},
        }
        for bi, bname in enumerate(budgets):
            row = {}
            for mi, method in enumerate(METHOD_IDS):
                charged = np.stack([r["charged"][bi, mi] for r in res])           # [S, Q]
                rank = np.stack([r["rank"][bi, mi] for r in res])
                step = budgets[bname] / nq
                spent = charged.sum(axis=1) * step
                if method == "gauss":
                    row[method] = {
                        "gaussian_sigma_on_mean_embedding": gauss_sigmas[name][bname],
                        "session_membership_bound_of_sigma": gauss_bounds[name][bname],
                        "session_budget_nats": budgets[bname],
                        "max_posterior_normalisation_error": float(max(r["norm_err"][bi, mi] for r in res)),
                        "internal_posterior_attack_accuracy_mean": float(np.mean([r["attack"][bi, mi] for r in res])),
                        "internal_posterior_confidence_mean": float(np.mean([r["confidence"][bi, mi] for r in res])),
                    }
                    continue
                row[method] = {
                    "zero_information_query_rate": float(1 - charged.mean()),
                    "mean_charged_queries": float(charged.sum(axis=1).mean()),
                    "mean_mi_consumed_nats": float(spent.mean()),
                    "max_mi_consumed_nats": float(spent.max()),
                    "session_budget_nats": budgets[bname],
                    "per_query_step_nats": step,
                    "budget_never_exceeded": bool(spent.max() <= budgets[bname] + 1e-12),
                    "mean_effective_rank_on_charged": float(rank[charged == 1].mean()) if charged.any() else 0.0,
                    "max_posterior_normalisation_error": float(max(r["norm_err"][bi, mi] for r in res)),
                    "internal_posterior_attack_accuracy_mean": float(np.mean([r["attack"][bi, mi] for r in res])),
                    "internal_posterior_confidence_mean": float(np.mean([r["confidence"][bi, mi] for r in res])),
                }
            extras["pac"][name]["per_budget"][bname] = row

    # -------- per ROUGE variant
    for var in variants:
        cand_r = A[f"cand_rouge_{var}"]                  # [Q,100,3]
        pac_r = A[f"pac_rouge_{var}"]                    # [Q,200,3]
        dp_r = A[f"dp_rouge_{var}"]                      # [Q,100,3]
        M = {}
        M["zero_shot"] = pack_method(cand_r[:, 0])
        M["zero_shot_pool_mean"] = pack_method(cand_r.mean(axis=1))
        M["direct_4shot_dp_protocol"] = pack_method(dp_r.mean(axis=1))
        M["direct_4shot_pac_protocol"] = pack_method(pac_r.mean(axis=1))
        M["nonprivate_esa_dp"] = pack_method(picks_to_scores(dp_nonprivate, cand_r))
        public = np.array([(A["cand_emb"][q] @ A["cand_emb"][q].mean(axis=0)).argmax() for q in range(nq)])
        M["public_centroid"] = pack_method(picks_to_scores(public, cand_r))
        main = settings["main"]
        M["nonprivate_esa_pac"] = pack_method(
            np.stack([cand_r[np.arange(nq), main["picks"][:, w]] for w in range(C.N_WORLDS)]))
        supp = settings["supp"]
        M["nonprivate_esa_supp"] = pack_method(
            np.stack([cand_r[np.arange(nq), supp["picks"][:, w]] for w in range(C.N_WORLDS)]))
        for eps in C.DP_EPS:
            M[f"dp_esa_eps{eps}"] = pack_method(picks_to_scores(dp_picks[f"eps{eps}"], cand_r))
        for name, tag in (("main", ""), ("supp", "_supp")):
            res = sess[name]
            for bi, bname in enumerate(budgets):
                for mi, method in enumerate(METHOD_IDS):
                    picks = np.stack([r["picks"][bi, mi] for r in res]).astype(np.int64)   # [S, Q]
                    key = (f"gauss_matched{tag}_{bname}" if method == "gauss" else f"pac_{method}{tag}_{bname}")
                    M[key] = pack_method(picks_to_scores(picks, cand_r))

        stats = {k: summarise(v, C.SEEDS["bootstrap"]) for k, v in M.items()}
        all_results[var] = {k: {"mean": v["mean"].tolist(), "sd_over_repeats": v["sd_over_repeats"].tolist(),
                                "n_repeats": v["n_repeats"], "mc_halfwidth95": v["mc_halfwidth95"].tolist(),
                                "query_ci95_low": v["query_ci95"][0].tolist(),
                                "query_ci95_high": v["query_ci95"][1].tolist()} for k, v in stats.items()}
        if var == "plain":
            for slot in range(nq):
                for k, v in stats.items():
                    per_query_rows.append([slot, plan["query_indices"][slot], k, *[round(x, 6) for x in v["per_query"][slot]]])

        pairs = []
        for eps in C.DP_EPS:
            pairs.append((f"pac_select_eps{eps}", f"dp_esa_eps{eps}", "matched_reference_point"))
            pairs.append((f"pac_select_mia060", f"dp_esa_eps{eps}", "mia060_vs_dp"))
            pairs.append((f"pac_mean_eps{eps}", f"dp_esa_eps{eps}", "mean_embedding_matched"))
        for bname in budgets:
            pairs.append((f"pac_select_{bname}", f"pac_mean_{bname}", "select_vs_mean"))
            pairs.append((f"pac_select_{bname}", "public_centroid", "private_info_vs_public"))
            pairs.append((f"pac_select_{bname}", "zero_shot", "vs_zero_shot"))
            pairs.append((f"pac_select_supp_{bname}", "public_centroid", "supp_private_info_vs_public"))
            pairs.append((f"pac_select_{bname}", f"gauss_matched_{bname}", "select_vs_matched_gaussian"))
            pairs.append((f"pac_mean_{bname}", f"gauss_matched_{bname}", "mean_pac_vs_matched_gaussian"))
            pairs.append((f"pac_select_supp_{bname}", f"gauss_matched_supp_{bname}", "supp_select_vs_matched_gaussian"))
        for eps in C.DP_EPS:
            pairs.append((f"dp_esa_eps{eps}", "public_centroid", "private_info_vs_public"))
            pairs.append((f"dp_esa_eps{eps}", "zero_shot", "vs_zero_shot"))
        pairs += [("nonprivate_esa_pac", "nonprivate_esa_dp", "baseline_difference"),
                  ("nonprivate_esa_pac", "public_centroid", "private_info_vs_public"),
                  ("nonprivate_esa_dp", "public_centroid", "private_info_vs_public"),
                  ("nonprivate_esa_dp", "zero_shot", "vs_zero_shot"),
                  ("nonprivate_esa_pac", "zero_shot", "vs_zero_shot"),
                  ("direct_4shot_dp_protocol", "nonprivate_esa_dp", "direct_vs_esa"),
                  ("pac_select_mia060", "pac_select_supp_mia060", "main_vs_replacement_world")]
        for a, b, kind in pairs:
            c = compare(M[a], M[b], C.SEEDS["bootstrap"] + 1)
            comparisons.append({"variant": var, "kind": kind, "a": a, "b": b, **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in c.items()}})

    # -------- DP bookkeeping
    nq_ = nq
    dp_nonpriv_agree = {}
    for eps in C.DP_EPS:
        dp_nonpriv_agree[f"eps{eps}"] = float((dp_picks[f"eps{eps}"] == dp_nonprivate[None, :]).mean())
    extras["dp"] = {"selection_agreement_with_nonprivate_dp": dp_nonpriv_agree, "n_repeats": args.dp_reps}
    for name in settings:
        res = sess[name]
        for bi, bname in enumerate(budgets):
            for mi, method in enumerate(METHOD_IDS):
                picks = np.stack([r["picks"][bi, mi] for r in res])
                truth = np.stack([settings[name]["picks"][:, r["world"]] for r in res])
                extras["pac"][name]["per_budget"][bname][method]["selection_agreement_with_true_world_pick"] = \
                    float((picks == truth).mean())
                extras["pac"][name]["per_budget"][bname][method]["selection_agreement_with_dp_nonprivate"] = \
                    float((picks == dp_nonprivate[None, :]).mean())

    # -------- cost / runtime
    gen = C.read_json(out / "runtime" / "generation.json", {})
    extras["runtime"] = {"evaluation_seconds": time.time() - t_start,
                         "generation": gen,
                         "llm_calls": gen.get("llm_calls"), "gpu_hours_generation": (gen.get("seconds", 0) / 3600),
                         "peak_gpu_memory_gb": gen.get("peak_gpu_gb"),
                         "teacher_calls_per_query": C.N_PAC_GROUPS + C.N_TEACHERS,
                         "candidate_calls_per_query": C.N_CANDIDATES}

    # -------- save
    C.write_json(out / "privacy_accounting.json", {
        "dp": acct,
        "pac": {"budgets_nats": budgets,
                "membership_bound_reference": {k: C.invert_mi_to_bound(v) for k, v in budgets.items()},
                "session_length": nq, "per_query_step_nats": {k: v / nq for k, v in budgets.items()},
                "worlds": C.N_WORLDS, "prior": 0.5,
                "label": "MIA-bound reference points (not an equivalent-DP or identical-protection claim)"}})
    C.write_json(out / "dp_results.json", {
        "protocol": "original DP-ESA: sum of 100 teacher embeddings + N(0, sigma^2 I), divide by 100, cosine argmax",
        "repeats": args.dp_reps, "noise_seed_base": C.SEEDS["dp_noise"], "results": {
            v: {k: x for k, x in all_results[v].items() if k.startswith(("dp_", "nonprivate_esa_dp", "zero_shot", "direct_4shot_dp"))}
            for v in all_results},
        "extras": extras["dp"], "accounting": acct})
    C.write_json(out / "pac_results.json", {
        "protocol": "Select-first PAC-ESA with Round 17 pac_step; 128 complement-paired worlds",
        "sessions": args.pac_sessions, "session_seed_base": C.SEEDS["pac_sessions"],
        "matched_gaussian_sigma": gauss_sigmas, "matched_gaussian_session_bound": gauss_bounds,
        "results": {v: {k: x for k, x in all_results[v].items() if k.startswith(("pac_", "gauss_matched", "nonprivate_esa_pac", "nonprivate_esa_supp", "public_centroid"))}
                    for v in all_results},
        "extras": extras["pac"], "budgets": budgets})
    C.write_json(out / "all_method_results.json", {"variants": variants, "results": all_results,
                                                    "candidate_hashes_sha256": cand_hash_all})
    C.write_json(out / "paired_comparison_all.json", comparisons)
    C.write_json(out / "evaluation_extras.json", extras)
    with open(out / "per_query_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slot", "test_index", "method", "rouge1", "rouge2", "rougeL"])
        w.writerows(per_query_rows)
    np.savez_compressed(out / "arrays" / "dp_picks.npz", **dp_picks, nonprivate=dp_nonprivate)
    np.savez_compressed(
        out / "arrays" / "pac_picks.npz",
        **{f"{name}_picks": np.stack([r["picks"] for r in sess[name]]) for name in settings},
        **{f"{name}_worlds": np.array([r["world"] for r in sess[name]]) for name in settings},
        **{f"{name}_charged": np.stack([r["charged"] for r in sess[name]]) for name in settings})
    log(f"evaluation done in {time.time() - t_start:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dp-reps", type=int, default=1000)
    ap.add_argument("--pac-sessions", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=24)
    evaluate(ap.parse_args())


if __name__ == "__main__":
    main()
