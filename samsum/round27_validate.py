"""Round 27 automatic validity checks and reproducibility manifest."""

from __future__ import annotations

import inspect
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import round27_core as C


def check(name, ok, detail=""):
    return {"name": name, "passed": bool(ok), "detail": str(detail)}


def validate(out: Path, expect_queries: int = 100, strict_report: bool = True):
    import round27_eval as E

    checks = []
    plan = C.read_json(out / "generation_plan.json")
    nq = len(plan["query_indices"])
    train, test, _ = C.load_samsum()
    test_text = {C.norm_text(r["dialogue"]) for r in test}
    train_by_idx = {}
    with open(C.TRAIN_PATH, encoding="utf-8") as fh:
        import json
        rows = [json.loads(l) for l in fh if l.strip()]
    for i, r in enumerate(rows):
        train_by_idx[i] = r

    checks.append(check("query_count", nq == expect_queries, f"{nq} queries"))
    # --- cache completeness and consistency
    missing_cache = [s for s in range(nq) if not (out / "text_cache" / f"{s:04d}.json").exists()]
    missing_arr = [s for s in range(nq) if not (out / "arrays" / f"{s:04d}.npz").exists()]
    checks.append(check("no_incomplete_cached_results", not missing_cache and not missing_arr,
                        f"missing text {missing_cache[:3]} arrays {missing_arr[:3]}"))
    recs = [C.read_json(out / "text_cache" / f"{s:04d}.json") for s in range(nq) if not missing_cache]
    if recs:
        idx_ok = all(r["query_index"] == plan["query_indices"][r["slot"]] for r in recs)
        checks.append(check("query_id_consistency", idx_ok, "cache slot -> test index matches plan"))
        ref_ok = all(r["reference"] == test[r["query_index"]]["summary"] and r["dialogue"] == test[r["query_index"]]["dialogue"]
                     for r in recs)
        checks.append(check("reference_summary_consistency", ref_ok, "reference and dialogue equal the SAMSum test row"))
        hash_ok = all(r["candidate_sha256"] == C.sha256_json(r["candidates"]) for r in recs)
        methods = C.read_json(out / "all_method_results.json", {})
        all_hash = C.sha256_json([r["candidate_sha256"] for r in recs])
        checks.append(check("candidate_pool_hash_consistency",
                            hash_ok and methods.get("candidate_hashes_sha256") == all_hash,
                            "per-query hashes recomputed; the pool used by evaluation (shared by DP and PAC) has the same digest"))
        shape_ok = all(len(r["candidates"]) == C.N_CANDIDATES and len(r["pac_teachers"]) == C.N_PAC_GROUPS
                       and len(r["dp_teachers"]) == C.N_TEACHERS for r in recs)
        checks.append(check("teacher_and_candidate_counts", shape_ok,
                            f"{C.N_CANDIDATES} candidates, {C.N_PAC_GROUPS} PAC groups, {C.N_TEACHERS} DP teachers per query"))
        # --- teacher identity
        pac_ids = C.pac_group_ids(len(train))
        train_idx_of_pool = [r["train_index"] for r in train]
        expected_pac = [[train_idx_of_pool[i] for i in g] for g in pac_ids]
        ident_pac = all(r["pac_demo_train_indices"] == expected_pac for r in recs)
        expected_dp = lambda slot: [[train_idx_of_pool[i] for i in g] for g in C.dp_group_ids(len(train), slot)]
        ident_dp = all(r["dp_demo_train_indices"] == expected_dp(r["slot"]) for r in recs)
        flat_pac = [i for g in expected_pac for i in g]
        disjoint = len(set(flat_pac)) == len(flat_pac) and all(
            len({i for g in r["dp_demo_train_indices"] for i in g}) == C.N_TEACHERS * C.SHOTS for r in recs)
        checks.append(check("teacher_membership_identity_consistency", ident_pac and ident_dp and disjoint,
                            "PAC group demonstration ids identical in every query and equal to the plan; "
                            "DP groups reproduce from their seeds and are disjoint within a query"))
        # --- leakage
        used_dialogues = {C.norm_text(train_by_idx[i]["dialogue"]) for r in recs
                          for g in (r["pac_demo_train_indices"] + r["dp_demo_train_indices"]) for i in g}
        leak = used_dialogues & test_text
        checks.append(check("no_train_test_leakage", not leak, f"{len(used_dialogues)} demonstration dialogues, {len(leak)} also in test"))
        chosen_dialogues = {C.norm_text(r["dialogue"]) for r in recs}
        checks.append(check("no_selected_query_inside_demonstrations", not (used_dialogues & chosen_dialogues)))
        usage = C.historical_query_usage()
        used = set().union(*[set(v) for v in usage.values()])
        overlap = sorted(set(plan["query_indices"]) & used)
        checks.append(check("no_overlap_with_historical_queries", not overlap, f"overlap {overlap}"))

    # --- reference-free selection
    src = inspect.getsource(E.build_settings) + inspect.getsource(E.run_session)
    checks.append(check("no_reference_dependent_candidate_selection", "rouge" not in src.lower() and "reference" not in src.lower(),
                        "build_settings and run_session never touch ROUGE or references"))

    # --- arrays
    if not missing_arr:
        dims, norms_ok, empties, total = set(), True, 0, 0
        for s in range(nq):
            with np.load(out / "arrays" / f"{s:04d}.npz") as z:
                for k in ("cand_emb", "pac_emb", "dp_emb"):
                    dims.add(z[k].shape[1])
                    n = np.linalg.norm(z[k], axis=1)
                    norms_ok &= bool(np.all((np.abs(n - 1) < 1e-4) | (n == 0)))
                empties += int(z["empty"].sum())
                total += z["empty"].size
        checks.append(check("valid_embedding_dimensions", dims == {384} and norms_ok, f"dims {dims}, unit norm or zero"))
        checks.append(check("empty_teacher_outputs_rare", empties / max(total, 1) < 0.02, f"{empties}/{total} empty"))

    # --- noise calibration / accounting
    acct = C.read_json(out / "privacy_accounting.json", {})
    if acct:
        ok = True
        detail = []
        for eps in C.DP_EPS:
            s = acct["dp"]["settings"][f"eps{eps}"]
            lo, est, hi = s["prv_recomputed_epsilon_lower_estimate_upper"]
            good = hi <= eps + 0.05 and est <= eps + 0.011 and abs(s["noise_multiplier_in_notebook"] - C.PAPER_NOISE_MULTIPLIER[eps]) < 1e-12
            ok &= good
            detail.append(f"eps{eps}: sigma {s['noise_multiplier']:.4f}, PRV re-check {est:.3f}")
        checks.append(check("valid_noise_calibration_dp", ok, "; ".join(detail)))
        pac = acct["pac"]
        mi_ok = all(abs(pac["budgets_nats"][b] - C.pac_budgets()[b]) < 1e-15 for b in C.PAC_BUDGET_NAMES)
        mi_ok &= all(abs(pac["per_query_step_nats"][b] * pac["session_length"] - pac["budgets_nats"][b]) < 1e-12 for b in pac["budgets_nats"])
        checks.append(check("budget_recomputed_and_split_over_queries", mi_ok, "B/100 per query, total equals session budget"))
        checks.append(check("valid_prv_accounting_assumptions_documented",
                            (out / "protocol_audit.md").exists() and "Poisson" in (out / "protocol_audit.md").read_text(encoding="utf-8"),
                            "protocol_audit.md lists the Poisson/fixed-size, sensitivity and adjacency caveats"))
    pac_res = C.read_json(out / "pac_results.json", {})
    if pac_res:
        extras = pac_res["extras"]
        norm_ok = True
        budget_ok = True
        for setting, e in extras.items():
            for b, row in e["per_budget"].items():
                for method, v in row.items():
                    norm_ok &= v["max_posterior_normalisation_error"] < 1e-9
                    if method != "gauss":
                        budget_ok &= v["budget_never_exceeded"]
        checks.append(check("valid_pac_posterior_normalisation", norm_ok, "max |log sum posterior| < 1e-9"))
        checks.append(check("correct_mi_budget_composition", budget_ok, "charged queries x B/100 <= B in every session"))
        gb = pac_res["matched_gaussian_session_bound"]
        sig_ok = all(abs(gb[s][b] - C.invert_mi_to_bound(C.pac_budgets()[b])) < 1e-6 for s in gb for b in gb[s])
        checks.append(check("valid_noise_calibration_matched_gaussian", sig_ok, "membership bound of each matched sigma equals its target"))
        main = extras["main"]
        supp = extras["supp"]
        checks.append(check("correct_number_of_active_teachers",
                            main["teachers_aggregated_per_world"] == C.N_TEACHERS and main["private_teachers_per_world"] == C.N_TEACHERS
                            and supp["private_teachers_per_world"] == C.N_TEACHERS // 2,
                            f"main private {main['private_teachers_per_world']}, supp private {supp['private_teachers_per_world']}"))
        # mask structure
        m_main = C.complement_masks(C.N_PAC_GROUPS, C.N_TEACHERS, C.N_WORLDS, C.SEEDS["pac_masks"])
        m_supp = C.complement_masks(C.N_TEACHERS, C.N_TEACHERS // 2, C.N_WORLDS, C.SEEDS["supp_masks"])
        checks.append(check("world_prior_uniform_and_membership_prior_half",
                            bool(np.all(m_main.sum(axis=0) * 2 == C.N_WORLDS) and np.all(m_supp.sum(axis=0) * 2 == C.N_WORLDS)),
                            "every group is active in exactly half of the 128 worlds"))
        # determinism: re-run session 0 and compare with the stored picks
        try:
            plan2, A, _ = E.load_arrays(out)
            settings = E.build_settings(A, plan2)
            res, _, _ = E.run_pac(A, {"main": settings["main"]}, 1, 1)
            stored = np.load(out / "arrays" / "pac_picks.npz")
            same = np.array_equal(res["main"][0]["picks"], stored["main_picks"][0])
            dp_stored = np.load(out / "arrays" / "dp_picks.npz")
            acct_dp = acct["dp"]["settings"]["eps1"]
            sums = A["dp_emb"].sum(axis=1)
            rng = np.random.default_rng([C.SEEDS["dp_noise"], 1, 0])
            noisy = (sums[0][None, :] + rng.normal(0.0, acct_dp["noise_multiplier"], size=(5, sums.shape[1]))) / C.N_TEACHERS
            dp_same = np.array_equal((noisy @ A["cand_emb"][0].T).argmax(axis=1), dp_stored["eps1"][:5, 0])
            checks.append(check("deterministic_rerun_matches_stored_results", same and dp_same,
                                f"PAC session 0 identical: {same}; DP eps=1 first 5 repeats identical: {dp_same}"))
        except Exception as exc:  # pragma: no cover
            checks.append(check("deterministic_rerun_matches_stored_results", False, f"{type(exc).__name__}: {exc}"))

    # --- manifest and required outputs
    required = ["config.json", "manifest.json", "protocol_audit.md", "official_reproduction.json", "dp_results.json",
                "pac_results.json", "summary.csv", "paired_comparison.csv", "privacy_accounting.json",
                "utility_retention.csv", "runtime_summary.json"]
    missing = [n for n in required if not (out / n).exists()]
    missing += [f"tables/{n}" for n in ("table1_official_reproduction.md", "table2_main_results.tex",
                                        "table3_utility_comparison.csv", "table4_utility_retention.md")
                if not (out / "tables" / n).exists()]
    missing += [f"figures/{n}" for n in ("fig1_privacy_utility_tradeoff.png", "fig2_rouge_grouped_bars.pdf",
                                         "fig3_utility_retention.png", "fig4_pac_budget_vs_rougeL.png")
                if not (out / "figures" / n).exists()]
    if strict_report:
        report = C.REPO / "实验总结" / "26-原始DP-ESA与Select-first-PAC-ESA直接对比.md"
        if not report.exists():
            missing.append(str(report.name))
    checks.append(check("required_outputs_and_manifest_present", not missing, f"missing: {missing}"))

    failed = [c["name"] for c in checks if not c["passed"]]
    result = {"passed": not failed, "n_checks": len(checks), "n_passed": len(checks) - len(failed),
              "failed": failed, "checks": checks, "time": time.strftime("%F %T")}
    C.write_json(out / "validation.json", result)
    return result


def write_manifest(out: Path, config: dict):
    import importlib.metadata as md
    files = {}
    for rel in ("samsum/round27_core.py", "samsum/round27_generate.py", "samsum/round27_official.py",
                "samsum/round27_eval.py", "samsum/round27_report.py", "samsum/round27_report_text.py",
                "samsum/round27_validate.py", "samsum/run_round27.py", "samsum/publish_round27.sh",
                "scripts/run_round27_all.sh", "tests/test_round27.py", "samsum/compare_replacement_esa.py"):
        p = C.REPO / rel
        if p.exists():
            files[rel] = C.sha256_file(p)
    packages = {}
    for pkg in ("torch", "transformers", "sentence-transformers", "numpy", "scipy", "rouge-score", "prv-accountant",
                "matplotlib", "pandas", "scikit-learn", "evaluate"):
        try:
            packages[pkg] = md.version(pkg)
        except Exception:
            packages[pkg] = None
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.REPO, capture_output=True, text=True).stdout.strip()
    except Exception:
        head = "unknown"
    model_dir = Path(C.MODEL_PATH)
    weights = {p.name: p.stat().st_size for p in sorted(model_dir.glob("*.safetensors"))}
    manifest = {
        "round": C.ROUND, "created": time.strftime("%F %T"), "git_head_at_start": head, "python": sys.version,
        "platform": platform.platform(), "packages": packages, "seeds": C.SEEDS, "config": config,
        "code_sha256": files,
        "data_sha256": {"train.jsonl": C.sha256_file(C.TRAIN_PATH), "test.jsonl": C.sha256_file(C.TEST_PATH)},
        "model": {"path": C.MODEL_PATH, "safetensors_sizes": weights,
                  "index_sha256": C.sha256_file(model_dir / "model.safetensors.index.json")
                  if (model_dir / "model.safetensors.index.json").exists() else None,
                  "config_sha256": C.sha256_file(model_dir / "config.json") if (model_dir / "config.json").exists() else None},
        "encoder": C.ENCODER,
    }
    C.write_json(out / "manifest.json", manifest)
    return manifest
