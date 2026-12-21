"""Round 28 diagnostics, statistics, tables, figures, and the Chinese report."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import round28_core as C


def _mean_rougeL(scored_plain):
    x = np.asarray(scored_plain, dtype=float)
    if x.ndim == 2:
        return float(100 * x[:, 2].mean())
    return float(100 * x[:, :, 2].mean())


def _per_query_L(scored_plain):
    x = np.asarray(scored_plain, dtype=float)
    if x.ndim == 2:
        return 100 * x[:, 2]
    return 100 * x[:, :, 2].mean(axis=0)


def collect_method_bank(zero, dp, main_sim, arrays, worlds):
    rouge_p = arrays["cand_rouge_plain"]
    rouge_s = arrays["cand_rouge_stem"]
    bank = {}
    for name, rec in zero["scored"].items():
        bank[name] = rec
    for name, rec in dp.items():
        bank[name] = rec
    # Non-private PAC ESA: average over worlds
    nq = rouge_p.shape[0]
    picks_w = np.stack([C.picks_to_rouge(worlds["picks"][:, w], rouge_p) for w in range(C.N_WORLDS)])
    bank["nonprivate_esa_pac"] = {
        "plain": picks_w, "stem": np.stack([C.picks_to_rouge(worlds["picks"][:, w], rouge_s) for w in range(C.N_WORLDS)]),
        "stochastic": True,
    }
    if main_sim:
        results, _cal = main_sim
        mapping = {
            "pac_select": "pac_select_mia060",
            "pac_mean": "pac_mean_mia060",
            "pac_select_prior": "p4_pac_select_prior_mia060",
            "pac_select_always": "p7_pac_select_always_mia060",
            "pac_select_adaptive": "p8_pac_select_adaptive_mia060",
            "pac_select_support": "p6_pac_select_support_mia060",
            "g1_mean_r17": "g1_mean_r17_mia060",
            "g2_mean_fw": "g2_mean_fw_mia060",
            "g3_mean_fw_span": "g3_mean_fw_span_mia060",
            "g4_select_fw_all": "g4_select_fw_all_mia060",
            "g5_select_fw_support": "g5_select_fw_support_mia060",
            "g6_select_fw_span": "g6_select_fw_span_mia060",
            "g7_select_iso_mi": "g7_select_iso_mi_mia060",
        }
        for src, dst in mapping.items():
            picks, scores, fid, att = C_pack(results, src, rouge_p)
            _, scores_s, _, _ = C_pack(results, src, rouge_s)
            worlds_s = np.array([r["world"] for r in results], dtype=int)
            bank[dst] = {
                "picks": picks, "plain": scores, "stem": scores_s,
                "fidelity": fid, "attack": att, "stochastic": True,
                "worlds": worlds_s,
                "noise_theory": float(np.mean([r.get("noise_theory", {}).get(src, 0.0) for r in results])),
                "noise_actual": float(np.mean([r.get("noise_actual", {}).get(src, 0.0) for r in results])),
            }
        if "g7_select_iso_mi_mia060" in bank:
            bank["p3_pac_select_iso_mia060"] = bank["g7_select_iso_mi_mia060"]
    return bank


def C_pack(results, method, rouge):
    from round28_pac import pack_method_scores
    return pack_method_scores(results, method, rouge)


def phase6_diagnostics(worlds, arrays, bank, support):
    cand = worlds["cand"]
    picks = worlds["picks"]
    rouge = arrays["cand_rouge_plain"]
    nq = picks.shape[0]
    rows = []
    for q in range(nq):
        sup = support["supports"][q]
        sel_emb = cand[q, picks[q]]
        # pairwise embedding similarity and ROUGE gap among world-selected candidates
        if len(sup) >= 2:
            e = cand[q, sup]
            sim = e @ e.T
            iu = np.triu_indices(len(sup), 1)
            mean_sim = float(sim[iu].mean())
            rl = rouge[q, sup, 2]
            rouge_gap = float(rl.max() - rl.min())
        else:
            mean_sim, rouge_gap = 1.0, 0.0
        # covariance rank of one-hot world outputs
        basis = C.world_span_basis(worlds["onehot"][q])
        rows.append({
            "query": q,
            "support_size": int(support["support_size"][q]),
            "entropy": float(support["entropy"][q]),
            "max_prob": float(support["maxp"][q]),
            "margin": float(support["margin"][q]),
            "cov_rank": int(basis.shape[1]),
            "mean_selected_cosine": mean_sim,
            "support_rougeL_gap": 100 * rouge_gap,
            "mode_pick": int(support["mode"][q]),
        })
    # PAC agreement
    pac = bank.get("pac_select_mia060")
    if pac is not None:
        pac_picks = pac["picks"]
        mode = support["mode"]
        agree_mode = float((pac_picks == mode[None, :]).mean())
        # correlation with true world pick is fidelity
        fid = float(pac["fidelity"].mean())
    else:
        agree_mode, fid = float("nan"), float("nan")

    def bucket(sz):
        if sz == 1:
            return "1"
        if sz == 2:
            return "2"
        if sz <= 5:
            return "3-5"
        if sz <= 10:
            return "6-10"
        return ">10"

    groups = {}
    for r in rows:
        groups.setdefault(bucket(r["support_size"]), []).append(r)
    grouped = []
    pac_q = _per_query_L(bank["pac_select_mia060"]["plain"]) if "pac_select_mia060" in bank else None
    dp_q = _per_query_L(bank["d1_dp_esa_eps1"]["plain"]) if "d1_dp_esa_eps1" in bank else None
    z_q = _per_query_L(bank["b3_uniform_support"]["plain"]) if "b3_uniform_support" in bank else None
    for g, items in groups.items():
        idx = [it["query"] for it in items]
        grouped.append({
            "support_bucket": g,
            "n_queries": len(items),
            "mean_rougeL_pac": None if pac_q is None else float(pac_q[idx].mean()),
            "pac_minus_dp": None if pac_q is None or dp_q is None else float((pac_q[idx] - dp_q[idx]).mean()),
            "pac_minus_zero_mi": None if pac_q is None or z_q is None else float((pac_q[idx] - z_q[idx]).mean()),
            "mean_cov_rank": float(np.mean([it["cov_rank"] for it in items])),
            "mean_support_rouge_gap": float(np.mean([it["support_rougeL_gap"] for it in items])),
        })
    summary = {
        "mean_support_size": float(support["support_size"].mean()),
        "mean_entropy": float(support["entropy"].mean()),
        "mean_max_prob": float(support["maxp"].mean()),
        "mean_margin": float(support["margin"].mean()),
        "mean_cov_rank": float(np.mean([r["cov_rank"] for r in rows])),
        "pac_agreement_with_world_mode": agree_mode,
        "pac_true_world_fidelity": fid,
        "grouped": grouped,
        "per_query": rows,
    }
    return summary


def _indep_world_fidelity(picks_qw):
    """E[1{s(q,W')=s(q,W)}] when W' is independent of W, averaged over queries."""
    nq, nw = picks_qw.shape
    acc = []
    for q in range(nq):
        counts = np.bincount(picks_qw[q], minlength=C.N_CANDIDATES).astype(np.float64)
        p = counts / nw
        acc.append(float(np.sum(p * p)))
    return float(np.mean(acc)), np.asarray(acc)


def phase7_fidelity(worlds, arrays, bank, support):
    picks = worlds["picks"]
    scores = worlds["scores"]
    nq = picks.shape[0]
    disagree = worlds["disagree"]
    high_ent = support["entropy"] >= np.median(support["entropy"])
    indep_fid, indep_q = _indep_world_fidelity(picks)
    out = {}
    for name, rec in bank.items():
        if "picks" not in rec:
            continue
        p = np.asarray(rec["picks"])
        per_query_fid = None
        if p.ndim == 1:
            # deterministic world-independent: fidelity vs each world, then average
            fid = float(np.mean([(p == picks[:, w]).mean() for w in range(C.N_WORLDS)]))
            per_query_fid = np.mean([(p == picks[:, w]).astype(float) for w in range(C.N_WORLDS)], axis=0)
            regret = []
            agree = []
            for w in range(C.N_WORLDS):
                best = scores[:, w].max(axis=1)
                chosen = scores[np.arange(nq), w, p]
                regret.append(best - chosen)
                agree.append((p == picks[:, w]).astype(float))
            regret = float(np.mean(regret))
            teacher_agree = float(np.mean(agree))
            fid_dis = float(np.mean([(p[disagree] == picks[disagree, w]).mean() for w in range(C.N_WORLDS)])) if disagree.any() else float("nan")
        elif "worlds" in rec:
            sess_worlds = np.asarray(rec["worlds"])
            hits = []
            regrets = []
            dis_hits = []
            high_hits = []
            for s, w in enumerate(sess_worlds):
                true = picks[:, w]
                hits.append((p[s] == true).astype(float))
                best = scores[:, w].max(axis=1)
                chosen = scores[np.arange(nq), w, p[s]]
                regrets.append(best - chosen)
                if disagree.any():
                    dis_hits.append((p[s, disagree] == true[disagree]).mean())
                if high_ent.any():
                    high_hits.append((p[s, high_ent] == true[high_ent]).mean())
            per_query_fid = np.mean(hits, axis=0)
            fid = float(per_query_fid.mean())
            regret = float(np.mean(regrets))
            teacher_agree = fid
            fid_dis = float(np.mean(dis_hits)) if dis_hits else float("nan")
            rec_high = float(np.mean(high_hits)) if high_hits else float("nan")
        else:
            # World-independent stochastic samples: fidelity is agreement with an independent true world.
            per_query_fid = indep_q
            fid = indep_fid
            regret = float("nan")
            teacher_agree = fid
            fid_dis = float("nan")
            rec_high = float("nan")
        row = {
            "true_world_selection_accuracy": fid,
            "mean_embedding_regret": regret,
            "teacher_agreement": teacher_agree,
            "fidelity_on_disagreement": fid_dis,
            "n_disagreement": int(disagree.sum()),
            "n_high_entropy": int(high_ent.sum()),
        }
        if p.ndim == 2 and "worlds" in rec:
            row["fidelity_on_high_entropy"] = rec_high
        if per_query_fid is not None:
            row["per_query_fidelity"] = per_query_fid
        out[name] = row
    out["b5_indep_world_session"] = out.get("b5_indep_world_session", {})
    out["b5_indep_world_session"]["true_world_selection_accuracy"] = indep_fid
    out["b5_indep_world_session"]["per_query_fidelity"] = indep_q
    out["independent_world_expected_fidelity"] = indep_fid
    # World-dependent utility: variance of non-private ROUGE across worlds
    rouge = arrays["cand_rouge_plain"]
    world_rl = np.stack([100 * rouge[np.arange(nq), picks[:, w], 2] for w in range(C.N_WORLDS)])
    out["_world_utility"] = {
        "mean_nonprivate_rougeL": float(world_rl.mean()),
        "std_across_worlds": float(world_rl.mean(axis=1).std()),
        "mean_within_query_world_std": float(world_rl.std(axis=0).mean()),
        "max_within_query_world_range": float((world_rl.max(axis=0) - world_rl.min(axis=0)).mean()),
        "note": "SAMSum references are independent of the PAC world; ROUGE is a weak measure of world-dependent utility.",
    }
    return out


def run_statistics(bank, cfg, fidelity):
    seed = cfg["seeds"]["bootstrap"]
    B = int(cfg["bootstrap_resamples"])
    comps = []
    p_for_holm = []
    holm_ids = []
    for spec in cfg["primary_comparisons"]:
        a, b = spec["a"], spec["b"]
        rec = {"id": spec["id"], "a": a, "b": b, "metric": spec["metric"], "family": spec["family"]}
        if a not in bank or b not in bank:
            rec["status"] = "NOT_TESTED"
            comps.append(rec)
            continue
        if spec["metric"] == "true_world_fidelity":
            fa = fidelity.get(a, {}).get("true_world_selection_accuracy")
            fb = fidelity.get(b, {}).get("true_world_selection_accuracy")
            rec["a_value"] = fa
            rec["b_value"] = fb
            rec["delta"] = None if fa is None or fb is None else float(fa - fb)
            rec["status"] = "TESTED"
            rec["note"] = "true-world fidelity; query bootstrap uses per-query agreement"
            pa = fidelity.get(a, {}).get("per_query_fidelity")
            pb = fidelity.get(b, {}).get("per_query_fidelity")
            if pa is not None and pb is not None:
                diff = np.asarray(pa, dtype=float) - np.asarray(pb, dtype=float)
                lo, hi = C.paired_query_bootstrap(diff, repeats=B, seed=seed)
                rec["query_ci95"] = [float(lo), float(hi)]
                rec["p_raw"] = C.bootstrap_pvalue(diff, repeats=B, seed=seed + 1)
                rec["effect_size_cohens_d"] = C.cohens_d_paired(diff)
                rec["win_tie_loss"] = list(C.win_tie_loss(pa, pb))
            comps.append(rec)
            if spec["id"] in cfg["holm_family"] and rec.get("p_raw") is not None:
                p_for_holm.append(rec["p_raw"])
                holm_ids.append(spec["id"])
            continue
        da = _per_query_L(bank[a]["plain"])
        db = _per_query_L(bank[b]["plain"])
        diff = da - db
        lo, hi = C.paired_query_bootstrap(diff, repeats=B, seed=seed)
        p = C.bootstrap_pvalue(diff, repeats=B, seed=seed + 1)
        w, t, l = C.win_tie_loss(da, db)
        rec.update({
            "status": "TESTED",
            "a_rougeL": float(da.mean()),
            "b_rougeL": float(db.mean()),
            "delta": float(diff.mean()),
            "query_ci95": [float(lo), float(hi)],
            "p_raw": p,
            "effect_size_cohens_d": C.cohens_d_paired(diff),
            "win_tie_loss": [w, t, l],
            "n_queries": int(len(diff)),
        })
        xa = np.asarray(bank[a]["plain"], dtype=float)
        xb = np.asarray(bank[b]["plain"], dtype=float)
        if xa.ndim == 3 and xb.ndim == 3:
            sa = 100 * xa[:, :, 2].mean(axis=1)
            sb = 100 * xb[:, :, 2].mean(axis=1)
            rec["session_ci95_a"] = [float(x) for x in C.session_bootstrap(sa, repeats=min(B, 2000), seed=seed + 2)]
            rec["session_ci95_b"] = [float(x) for x in C.session_bootstrap(sb, repeats=min(B, 2000), seed=seed + 3)]
            n = min(len(xa), len(xb), 400)
            two = C.two_way_bootstrap(100 * (xa[:n, :, 2] - xb[:n, :, 2]), repeats=min(1000, B), seed=seed + 4)
            rec["two_way_ci95"] = [float(two[0]), float(two[1])]
            rec["mc_se_a"] = float(sa.std(ddof=1) / math.sqrt(len(sa))) if len(sa) > 1 else 0.0
            rec["mc_se_b"] = float(sb.std(ddof=1) / math.sqrt(len(sb))) if len(sb) > 1 else 0.0
        if spec["id"] in cfg["holm_family"]:
            p_for_holm.append(p)
            holm_ids.append(spec["id"])
        comps.append(rec)
    if p_for_holm:
        adj = C.holm_adjust(p_for_holm)
        adj_map = dict(zip(holm_ids, adj))
        for rec in comps:
            if rec["id"] in adj_map:
                rec["p_holm"] = float(adj_map[rec["id"]])
    return comps


def write_tables(out: Path, bank, comps, diagnostics, fidelity, accounting, cfg):
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    def dump(name, headers, rows):
        csv_path = tables / f"{name}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)
        md = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
        for r in rows:
            md.append("| " + " | ".join(str(x) for x in r) + " |")
        (tables / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        tex = ["\\begin{tabular}{" + "l" * len(headers) + "}", "\\hline",
               " & ".join(headers) + " \\\\", "\\hline"]
        for r in rows:
            tex.append(" & ".join(str(x) for x in r) + " \\\\")
        tex += ["\\hline", "\\end{tabular}", ""]
        (tables / f"{name}.tex").write_text("\n".join(tex), encoding="utf-8")

    def rl(name):
        return None if name not in bank else round(_mean_rougeL(bank[name]["plain"]), 4)

    dump("table1_dp_vs_pac",
         ["Method", "Budget", "ROUGE-L"],
         [
             ["Original DP-ESA", "eps=1", rl("d1_dp_esa_eps1")],
             ["Original DP-ESA", "eps=3", rl("d1_dp_esa_eps3")],
             ["Original DP-ESA", "eps=8", rl("d1_dp_esa_eps8")],
             ["Select-first PAC", "MI=0.0201", rl("pac_select_mia060")],
             ["Mean-embedding PAC", "MI=0.0201", rl("pac_mean_mia060")],
             ["Public centroid", "none", rl("b0_public_centroid")],
             ["Non-private ESA PAC", "none", rl("nonprivate_esa_pac")],
         ])
    dump("table2_mean_vs_select",
         ["Release", "Privacy", "ROUGE-L"],
         [
             ["Mean embedding", "PAC MI=0.0201", rl("pac_mean_mia060")],
             ["Select-first", "PAC MI=0.0201", rl("pac_select_mia060")],
             ["Mean embedding", "Gaussian DP eps=1", rl("d5_mean_gauss_dp_eps1")],
             ["Select-first", "Gaussian DP eps=1", rl("d2_select_gauss_dp_eps1")],
             ["Select-first", "Exponential mechanism eps=1", rl("d3_exp_mech_eps1")],
         ])
    dump("table3_calibration_covariance",
         ["Method", "ROUGE-L", "Label"],
         [
             ["G1 mean R17", rl("g1_mean_r17_mia060"), "finite/R17 Gaussian, not DP"],
             ["G2 mean FW", rl("g2_mean_fw_mia060"), "finite-world Gaussian, not DP"],
             ["G5 select FW support", rl("g5_select_fw_support_mia060"), "finite-world Gaussian, not DP"],
             ["G7/P3 select isotropic MI", rl("g7_select_iso_mi_mia060"), "PAC MI isotropic; P3 merged with G7"],
             ["PAC select", rl("pac_select_mia060"), "PAC MI accounting"],
             ["PAC select prior cov", rl("p4_pac_select_prior_mia060"), "PAC-style, prior covariance"],
             ["PAC select support", rl("p6_pac_select_support_mia060"), "support-restricted PAC; P6 without restriction equals P2"],
         ])
    dump("table4_zero_mi",
         ["Method", "ROUGE-L", "Uses realized world", "Accesses private teachers"],
         [
             ["B0 public centroid", rl("b0_public_centroid"), "no", "no"],
             ["B1 uniform public", rl("b1_uniform_public"), "no", "no"],
             ["B2 world-mode", rl("b2_world_mode"), "no", "yes"],
             ["B3 uniform support", rl("b3_uniform_support"), "no", "yes"],
             ["B4 freq support", rl("b4_freq_support"), "no", "yes"],
             ["B5 indep world session", rl("b5_indep_world_session"), "no", "yes"],
             ["B6 expected embedding", rl("b6_expected_embedding"), "no", "yes"],
             ["B7 support centroid", rl("b7_support_centroid"), "no", "yes"],
             ["B8 PAC marginal", rl("b8_pac_marginal"), "no", "yes"],
             ["Select-first PAC", rl("pac_select_mia060"), "yes", "yes"],
         ])
    fid_rows = []
    for name in ("pac_select_mia060", "b5_indep_world_session", "b2_world_mode", "nonprivate_esa_pac"):
        f = fidelity.get(name, {})
        fid_rows.append([name, f.get("true_world_selection_accuracy"), rl(name)])
    dump("table5_fidelity", ["Method", "True-world fidelity", "ROUGE-L"], fid_rows)
    stat_rows = []
    for rec in comps:
        stat_rows.append([rec["id"], rec["a"], rec["b"], rec.get("delta"), rec.get("query_ci95"),
                          rec.get("p_raw"), rec.get("p_holm"), rec.get("status")])
    dump("table6_significance",
         ["ID", "A", "B", "Delta", "Query CI", "p", "Holm p", "Status"], stat_rows)
    dump("table7_privacy_definitions",
         ["Method", "Protected unit", "Guarantee", "Notes"],
         [
             ["D1 DP-ESA", "training record", "nominal (eps, delta)-DP", "Poisson accountant; fixed-size sampling"],
             ["D2 Select-first Gaussian DP", "4-shot teacher group", "(eps, delta)-DP", "no subsampling amplification"],
             ["D3 Exponential mechanism", "4-shot teacher group", "pure eps-DP", "basic composition certified"],
             ["D4 Score-vector Gaussian DP", "4-shot teacher group", "(eps, delta)-DP", "vector L2 sensitivity"],
             ["D5 Mean-embedding Gaussian DP", "4-shot teacher group", "(eps, delta)-DP", "Delta=2/100"],
             ["PAC select-first", "group membership in finite worlds", "session MI / MIA bound", "not equivalent to DP"],
             ["G1-G6", "finite-world membership", "coupling MIA bound", "not formal DP"],
             ["G7/P3 isotropic PAC", "group membership in finite worlds", "same PAC MI budget", "isotropic covariance; not DP"],
             ["B2-B8", "none for realized world", "MI about realized world = 0", "not public-only; uses all worlds"],
         ])


def write_figures(out: Path, bank, diagnostics, fidelity, curves):
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figdir / f"{name}.pdf")
        fig.savefig(figdir / f"{name}.png", dpi=200)
        plt.close(fig)

    # Fig 1 privacy-utility: two panels, PAC MI and DP epsilon are not the same budget.
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    if curves and "pac_select" in curves:
        axes[0].plot([p.get("mi", p["bound"]) for p in curves["pac_select"]],
                     [p["rougeL"] for p in curves["pac_select"]], "o-", label="Select-first PAC")
        if "pac_mean" in curves:
            axes[0].plot([p.get("mi", p["bound"]) for p in curves["pac_mean"]],
                         [p["rougeL"] for p in curves["pac_mean"]], "s--", label="Mean PAC")
        if "g7_select_iso_mi" in curves:
            axes[0].plot([p.get("mi", p["bound"]) for p in curves["g7_select_iso_mi"]],
                         [p["rougeL"] for p in curves["g7_select_iso_mi"]], "^:", label="Isotropic PAC")
    axes[0].set_xlabel("PAC MI budget (nats) or membership bound")
    axes[0].set_ylabel("ROUGE-L")
    axes[0].legend(frameon=False, fontsize=8)
    dp_eps, dp_y = [], []
    for eps in (0.5, 1, 3, 8, 16):
        key = f"d1_dp_esa_eps{int(eps)}" if float(eps).is_integer() and eps in (1, 3, 8) else None
        if key and key in bank:
            dp_eps.append(eps); dp_y.append(_mean_rougeL(bank[key]["plain"]))
    if dp_eps:
        axes[1].plot(dp_eps, dp_y, "o-", label="Original DP-ESA")
    d2_eps, d2_y = [], []
    for eps in (0.5, 1, 3, 8, 16):
        key = f"d2_select_gauss_dp_eps{int(eps) if float(eps).is_integer() else eps}"
        if key in bank:
            d2_eps.append(eps); d2_y.append(_mean_rougeL(bank[key]["plain"]))
    if d2_eps:
        axes[1].plot(d2_eps, d2_y, "s--", label="Select-first Gaussian DP")
    axes[1].set_xlabel("DP epsilon (not comparable to PAC MI)")
    axes[1].set_ylabel("ROUGE-L")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "fig1_privacy_utility_tradeoff")

    # Fig 2 ROUGE vs membership bound
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    if curves:
        for method, series in curves.items():
            if method == "pac_select_fidelity" or not series or "rougeL" not in series[0]:
                continue
            ax.plot([p["bound"] for p in series], [p["rougeL"] for p in series], "o-", label=method)
    ax.set_xlabel("Membership upper bound")
    ax.set_ylabel("ROUGE-L")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig2_rouge_vs_membership_bound")

    # Fig 3 support size
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    sizes = [r["support_size"] for r in diagnostics["per_query"]]
    ax.hist(sizes, bins=np.arange(0.5, max(sizes) + 1.5, 1), color="C0", edgecolor="white")
    ax.set_xlabel("Candidate support size")
    ax.set_ylabel("Queries")
    save(fig, "fig3_support_size")

    # Fig 4 covariance rank
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ranks = [r["cov_rank"] for r in diagnostics["per_query"]]
    ax.hist(ranks, bins=np.arange(-0.5, max(ranks) + 1.5, 1), color="C2", edgecolor="white")
    ax.set_xlabel("Effective covariance rank")
    ax.set_ylabel("Queries")
    save(fig, "fig4_covariance_rank")

    # Fig 5 PAC vs DP vs zero-MI
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    names = ["b0_public_centroid", "b2_world_mode", "b3_uniform_support", "b8_pac_marginal",
             "pac_select_mia060", "d1_dp_esa_eps1", "d2_select_gauss_dp_eps1"]
    labels = ["Public", "World-mode", "Support", "PAC marg.", "PAC", "DP-ESA", "Select DP"]
    vals = [_mean_rougeL(bank[n]["plain"]) if n in bank else 0 for n in names]
    ax.bar(range(len(names)), vals, color="C0")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("ROUGE-L")
    save(fig, "fig5_pac_dp_zeromi")

    # Fig 6 fidelity vs budget
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    if curves and "pac_select_fidelity" in curves:
        series = curves["pac_select_fidelity"]
        ax.plot([p["bound"] for p in series], [p["fidelity"] for p in series], "o-")
    ax.set_xlabel("Membership upper bound")
    ax.set_ylabel("True-world selection accuracy")
    save(fig, "fig6_fidelity_vs_budget")

    # Fig 7 utility vs fidelity
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for name, lab in (("pac_select_mia060", "PAC"), ("b5_indep_world_session", "Indep world"),
                      ("b2_world_mode", "World-mode"), ("b0_public_centroid", "Public")):
        if name in bank and name in fidelity:
            ax.scatter(fidelity[name].get("true_world_selection_accuracy"), _mean_rougeL(bank[name]["plain"]), label=lab)
    ax.set_xlabel("True-world fidelity")
    ax.set_ylabel("ROUGE-L")
    ax.legend(frameon=False)
    save(fig, "fig7_utility_vs_fidelity")

    # Fig 8 contribution bars
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    items = [
        ("Public", "b0_public_centroid"),
        ("Mean PAC", "pac_mean_mia060"),
        ("Select PAC", "pac_select_mia060"),
        ("Iso Gauss", "g7_select_iso_mi_mia060"),
        ("FW support", "g5_select_fw_support_mia060"),
        ("Support MI0", "b3_uniform_support"),
    ]
    ax.bar(range(len(items)), [_mean_rougeL(bank[k]["plain"]) if k in bank else 0 for _, k in items])
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([a for a, _ in items], rotation=30, ha="right")
    ax.set_ylabel("ROUGE-L")
    save(fig, "fig8_contribution")


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "NA"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_report(path: Path, bank, comps, diagnostics, fidelity, gates, theorem, repro, cfg):
    def rl(name):
        return None if name not in bank else _mean_rougeL(bank[name]["plain"])

    def comp(cid):
        return next((c for c in comps if c["id"] == cid), {})

    lines = []
    A = lines.append
    A("# 第 28 轮：Select-first 机制贡献与零信息基线验证")
    A("")
    A("本轮在 Round 27 已经查看过的 100 条 SAMSum Query 上做机制诊断和消融，**不是**新的独立确认性测试。")
    A("全部数字由 `outputs/samsum/round28/` 的实测文件生成，不预先假定 PAC 优于 DP。")
    A("")
    A("## 摘要")
    A("")
    A(f"- Round 27 复现：{repro.get('status', 'NA')}。")
    A(f"- Select-first PAC ROUGE-L = {_fmt(rl('pac_select_mia060'))}；Mean-embedding PAC = {_fmt(rl('pac_mean_mia060'))}。")
    A(f"- 世界众数 / 均匀支撑 / PAC 边际：{_fmt(rl('b2_world_mode'))} / {_fmt(rl('b3_uniform_support'))} / {_fmt(rl('b8_pac_marginal'))}。")
    A(f"- Original DP-ESA ε=1 与 Select-first Gaussian DP ε=1：{_fmt(rl('d1_dp_esa_eps1'))} / {_fmt(rl('d2_select_gauss_dp_eps1'))}。")
    A("")
    A("## 逐条回答")
    A("")
    A("**1. Round 27 的结果是否能够复现？**")
    A("")
    A(repro.get("narrative", "复现细节见 round27_reproduction.csv。"))
    A("")
    A("**2. Select-first PAC 是否显著优于 Mean-embedding PAC？**")
    A("")
    c = comp("C1")
    A(f"C1 差值 {_fmt(c.get('delta'))}，Query 95% CI {c.get('query_ci95')}，Holm p = {_fmt(c.get('p_holm'), 4)}。判定：{gates.get('G2')}。")
    A("")
    A("**3. Select-first PAC 是否优于 Select-first Gaussian DP？**")
    A("")
    c = comp("C7")
    A(f"C7 是跨隐私定义的描述性比较，不能解释为同一保证下的效用差。差值 {_fmt(c.get('delta'))}，CI {c.get('query_ci95')}。判定：{gates.get('G7')}。")
    A("")
    A("**4. Select-first PAC 是否优于 DP Exponential Mechanism？**")
    A("")
    c = comp("C8")
    A(f"C8 同样是跨定义描述。差值 {_fmt(c.get('delta'))}，CI {c.get('query_ci95')}。")
    A("")
    A("**5. 在相同有限 World 隐私校准下，PAC 是否优于 Gaussian？**")
    A("")
    c = comp("C3")
    A(f"C3（PAC − 有限世界支撑高斯）差值 {_fmt(c.get('delta'))}，CI {c.get('query_ci95')}，Holm p = {_fmt(c.get('p_holm'), 4)}。判定：{gates.get('G4')}。")
    A("")
    A("**6. PAC covariance adaptation 到底贡献了多少？**")
    A("")
    c = comp("C2")
    A(f"C2（PAC − 同对象同支撑同 MI 校准的各向同性高斯）差值 {_fmt(c.get('delta'))}，CI {c.get('query_ci95')}。判定：{gates.get('G3')}。")
    A("")
    A("**7. Select-first 和 support restriction 分别贡献了多少？**")
    A("")
    A(f"Select-first PAC {_fmt(rl('pac_select_mia060'))}，Mean PAC {_fmt(rl('pac_mean_mia060'))}，支撑限制 PAC {_fmt(rl('p6_pac_select_support_mia060'))}，均匀支撑 {_fmt(rl('b3_uniform_support'))}。")
    A("")
    A("**8. 完全不知道真实 World 时，能否仍然取得 29.62 左右的 ROUGE-L？**")
    A("")
    A(f"世界众数 {_fmt(rl('b2_world_mode'))}，均匀支撑 {_fmt(rl('b3_uniform_support'))}，频率加权支撑 {_fmt(rl('b4_freq_support'))}，PAC 边际 {_fmt(rl('b8_pac_marginal'))}。这些方法不看真实 World，但 B2–B8 访问了全部潜在 World 的教师输出。")
    A("")
    A("**9. 为什么隐私预算变化几乎不影响 ROUGE？**")
    A("")
    A(f"平均支撑大小 {_fmt(diagnostics.get('mean_support_size'))}，平均最大候选概率 {_fmt(diagnostics.get('mean_max_prob'))}，PAC 与世界众数一致率 {_fmt(diagnostics.get('pac_agreement_with_world_mode'))}。分组结果见 `phase6_diagnostics.json`。若不同 World 选中的摘要 ROUGE 接近，则提高预算也很难改变下游分数。")
    A("")
    A("**10. PAC 是否真正利用了实际激活的私有教师组？**")
    A("")
    A(f"PAC 真实 World 选择忠实度 {_fmt(fidelity.get('pac_select_mia060', {}).get('true_world_selection_accuracy'))}；独立 World 基线 {_fmt(fidelity.get('b5_indep_world_session', {}).get('true_world_selection_accuracy'))}。判定：{gates.get('G6')}。")
    A("")
    A("**11. PAC 是否提高了对真实 World 的选择忠实度？**")
    A("")
    c = comp("C10")
    A(f"C10 忠实度差 {_fmt(c.get('delta'))}。忠实度是机制诊断，不能直接替代摘要质量。")
    A("")
    A("**12. 当前 SAMSum 实验是否适合验证 World-dependent privacy utility？**")
    A("")
    wu = fidelity.get("_world_utility", {})
    A(f"跨 World 的非私有 ROUGE-L 标准差 {_fmt(wu.get('std_across_worlds'))}，Query 内 World 极差均值 {_fmt(wu.get('max_within_query_world_range'))}。判定：{gates.get('G9')}。")
    A("")
    A("**13. Round 17 的 +9.51 到底来自哪些因素？**")
    A("")
    A(f"本轮同一批 Query 上，Select-first PAC 相对 Mean PAC 为 {_fmt((rl('pac_select_mia060') or 0) - (rl('pac_mean_mia060') or 0))}，"
      f"相对 Round 17 口径匹配高斯为 {_fmt((rl('pac_select_mia060') or 0) - (rl('g1_mean_r17_mia060') or 0))}，"
      f"相对有限世界支撑高斯为 {_fmt((rl('pac_select_mia060') or 0) - (rl('g5_select_fw_support_mia060') or 0))}。"
      "Round 17 的 +9.51 来自开发集上同时更换发布对象和校准口径，不能直接外推到本轮。")
    A("")
    A("**14. 当前有哪些结论可以直接写入 ACL 论文？**")
    A("")
    A("可以写入已经实测且口径清楚的数字：Round 27 复现结果、零信息基线 ROUGE、预先登记比较的区间，以及 PAC MI 与 DP ε 不可直接互换这一限制。")
    A("")
    A("**15. 哪些结论目前不能声称？**")
    A("")
    A("不能把 PAC MI 与 DP ε 当成同一隐私预算；不能把 B2–B8 称为 public-only 或 record-level DP；不能把不显著解释为没有泄漏；不能把本轮写成新的独立确认测试。")
    A("")
    A("**16. 最值得作为论文核心贡献的是哪一项？**")
    A("")
    pac_v, b3_v, g7_v = rl("pac_select_mia060"), rl("b3_uniform_support"), rl("g7_select_iso_mi_mia060")
    if pac_v is not None and b3_v is not None and abs(pac_v - b3_v) < 0.3:
        A(f"均匀支撑基线 ROUGE-L {_fmt(b3_v)} 已接近 Select-first PAC {_fmt(pac_v)}。本轮更支持把机制拆解和隐私评价方法写成核心贡献，而不是预先宣称 PAC 协方差带来效用优势。")
    elif pac_v is not None and g7_v is not None and pac_v - g7_v > 0.3:
        A(f"Select-first PAC {_fmt(pac_v)} 高于同预算各向同性对照 {_fmt(g7_v)}。协方差适应是候选贡献之一，但仍需与零信息基线一起报告。")
    else:
        A("核心贡献需按本轮表格中的实测差来写，不能预先指定 PAC privacy、Select-first 或协方差适应中的某一项。")
    A("")
    A("**17. 是否有必要继续 Round 29？**")
    A("")
    if gates.get("G9") == "FAIL":
        A("有必要。当前 SAMSum 参考与 World 无关，ROUGE 几乎测不到 World 依赖效用。Round 29 应更换任务或参考。")
    else:
        A("是否继续取决于 G6/G8/G9：若忠实度随预算上升但 ROUGE 不动，仍需要 World 依赖的下游任务。")
    A("")
    A("**18. 如果需要 Round 29，最小必要实验是什么？**")
    A("")
    A("最小补充是：在 World 会改变参考或任务标签的数据上，重复零信息基线与 Select-first PAC 的忠实度/效用对照。")
    A("")
    A("## 边际效用定理")
    A("")
    for s in theorem.get("derivation", []):
        A(f"- {s}")
    A("")
    A("## 关卡")
    A("")
    for k, v in gates.items():
        A(f"- {k}: {v}")
    A("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def decide_gates(repro, comps, bank, fidelity, diagnostics):
    def sig_positive(cid):
        c = next((x for x in comps if x["id"] == cid), None)
        if not c or c.get("status") != "TESTED" or c.get("delta") is None:
            return "NOT_TESTED"
        ci = c.get("query_ci95")
        holm = c.get("p_holm", c.get("p_raw"))
        if ci and ci[0] > 0 and holm is not None and holm < 0.05:
            return "PASS"
        if ci and ci[1] < 0 and holm is not None and holm < 0.05:
            return "FAIL"
        return "INCONCLUSIVE"

    g1 = "PASS" if repro.get("passed") else "FAIL"
    g2 = sig_positive("C1")
    g3 = sig_positive("C2")
    g4 = sig_positive("C3")
    # G5: PAC vs world-mode and uniform support; PASS only if both CIs lower > 0
    c4, c5 = sig_positive("C4"), sig_positive("C5")
    if c4 == "PASS" and c5 == "PASS":
        g5 = "PASS"
    elif c4 == "FAIL" or c5 == "FAIL":
        g5 = "FAIL"
    elif c4 == "NOT_TESTED" or c5 == "NOT_TESTED":
        g5 = "NOT_TESTED"
    else:
        g5 = "INCONCLUSIVE"
    c10 = next((x for x in comps if x["id"] == "C10"), {})
    if c10.get("delta") is None:
        g6 = "NOT_TESTED"
    elif c10["delta"] > 0.02:
        g6 = "PASS"
    elif c10["delta"] < -0.02:
        g6 = "FAIL"
    else:
        g6 = "INCONCLUSIVE"
    c7 = next((x for x in comps if x["id"] == "C7"), {})
    c8 = next((x for x in comps if x["id"] == "C8"), {})
    c9 = next((x for x in comps if x["id"] == "C9"), {})
    if c7.get("delta") is None or c8.get("delta") is None or c9.get("delta") is None:
        g7 = "NOT_TESTED"
    else:
        g7 = "PASS"
    # G8: fidelity increases with budget? filled later if curve exists
    g8 = "NOT_TESTED"
    wu = fidelity.get("_world_utility", {})
    if wu.get("mean_within_query_world_std") is None:
        g9 = "NOT_TESTED"
    elif wu["mean_within_query_world_std"] < 0.5:
        g9 = "FAIL"
    else:
        g9 = "INCONCLUSIVE"
    return {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6, "G7": g7, "G8": g8, "G9": g9}
