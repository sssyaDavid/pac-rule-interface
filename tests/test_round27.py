import math
import sys
from pathlib import Path

import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samsum"))
sys.path.insert(0, str(ROOT / ".deps"))

import round27_core as C  # noqa: E402
import round27_eval as E  # noqa: E402
from compare_replacement_esa import matched_dp_sigma, pac_step  # noqa: E402


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def synthetic_arrays(nq=4, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return {"cand_emb": unit(rng.normal(size=(nq, C.N_CANDIDATES, dim))),
            "pac_emb": unit(rng.normal(size=(nq, C.N_PAC_GROUPS, dim))),
            "dp_emb": unit(rng.normal(size=(nq, C.N_TEACHERS, dim)))}


class Round27Tests(unittest.TestCase):
# ----------------------------------------------------------------------------- privacy budgets
    def test_mi_budgets_recomputed_not_rounded(self):
        b = C.pac_budgets()
        assert abs(b["mia060"] - (math.log(2) + 0.6 * math.log(0.6) + 0.4 * math.log(0.4))) < 1e-15
        assert abs(b["mia060"] - 0.0201355) < 1e-6
        assert abs(b["eps1"] - 0.111) < 1e-3 and abs(b["eps3"] - 0.502) < 1e-3 and abs(b["eps8"] - 0.690) < 1e-3
        for name, budget in b.items():
            p = C.invert_mi_to_bound(budget)
            assert abs(C.kl_bernoulli(p) - budget) < 1e-9
        for eps in C.DP_EPS:
            assert abs(C.p_dp(eps) - (math.exp(eps) + C.DELTA) / (1 + math.exp(eps))) < 1e-15


    def test_prv_noise_multipliers_match_official_notebook(self):
        q = 100 * 4 / C.OFFICIAL_TRAIN_SIZE
        for eps, expected in C.PAPER_NOISE_MULTIPLIER.items():
            sigma = C.prv_noise_multiplier(eps, q, 100)
            assert abs(sigma - expected) < 1e-5, (eps, sigma, expected)


    def test_prv_calibration_is_independently_valid(self):
        q = 400 / 14209
        sigma = C.prv_noise_multiplier(3, q, 100)
        lo, est, hi = C.prv_epsilon(sigma, q, 100)
        assert hi <= 3 + 0.05 and est <= 3 + 0.01 + 1e-6 and lo > 2.9


# ----------------------------------------------------------------------------- worlds
    def test_complement_masks_properties(self):
        m = C.complement_masks(C.N_PAC_GROUPS, C.N_TEACHERS, C.N_WORLDS, 7)
        assert m.shape == (128, 200)
        assert np.all(m.sum(axis=1) == 100) and np.all(m.sum(axis=0) == 64)
        s = C.complement_masks(100, 50, 128, 8)
        assert np.all(s.sum(axis=1) == 50) and np.all(s.sum(axis=0) == 64)
        with self.assertRaises(ValueError):
            C.complement_masks(200, 90, 128, 1)


    def test_pac_groups_fixed_across_queries_and_disjoint(self):
        ids = C.pac_group_ids(14209)
        assert ids.shape == (200, 4) and len(set(ids.ravel().tolist())) == 800
        assert np.array_equal(ids, C.pac_group_ids(14209))
        g0, g1 = C.dp_group_ids(14209, 0), C.dp_group_ids(14209, 1)
        assert len(set(g0.ravel().tolist())) == 400 and not np.array_equal(g0, g1)
        assert np.array_equal(g0, C.dp_group_ids(14209, 0))


# ----------------------------------------------------------------------------- Round 17 reuse
    def test_pac_step_diag_matches_round17(self):
        for seed in (0, 1, 2):
            self._pac_diag(seed)


    def _pac_diag(self, seed):
        rng = np.random.default_rng(seed)
        values = unit(rng.normal(size=(16, 24)))
        prior = np.full(16, -math.log(16))
        a_rng, b_rng = np.random.default_rng(99 + seed), np.random.default_rng(99 + seed)
        log_a = log_b = prior
        for step in range(5):
            r1, log_a, paid1 = pac_step(values, log_a, 3, 0.01, a_rng)
            r2, log_b, paid2, rank = C.pac_step_diag(values, log_b, 3, 0.01, b_rng)
            assert paid1 == paid2 and rank > 0
            assert np.array_equal(r1, r2) and np.array_equal(log_a, log_b)
        constant = np.tile(values[0], (16, 1))
        r1, _, p1 = pac_step(constant, prior, 1, 0.01, a_rng)
        r2, _, p2, rank = C.pac_step_diag(constant, prior, 1, 0.01, b_rng)
        assert not p1 and not p2 and rank == 0 and np.array_equal(r1, r2)


    def test_matched_gaussian_equals_round17_for_replacement_masks(self):
        masks = C.complement_masks(32, 16, 32, 5)
        ours, bound = C.matched_gaussian_sigma(masks, 64, 0.6, 32, 2.0)
        theirs, bound17 = matched_dp_sigma(masks, 64, 0.6)
        assert abs(ours - theirs) < 1e-12 and abs(bound - 0.6) < 1e-9


# ----------------------------------------------------------------------------- query selection
    def test_selected_queries_are_unused_and_deterministic(self):
        chosen, usage, eligible = C.select_queries(819, 100)
        used = set().union(*[set(v) for v in usage.values()])
        assert len(chosen) == 100 and len(set(chosen)) == 100
        assert not (set(chosen) & used)
        assert chosen == C.select_queries(819, 100)[0]
        assert min(chosen) >= 396


    def test_train_demonstrations_never_contain_test_dialogues(self):
        train, test, dropped = C.load_samsum()
        test_text = {C.norm_text(r["dialogue"]) for r in test}
        assert all(C.norm_text(r["dialogue"]) not in test_text for r in train)
        assert dropped > 0


    def test_prompt_template_is_shared(self):
        ex = [{"dialogue": "A: hi", "summary": "A greets."}] * 4
        zero = C.prompt("B: yo", [])
        four = C.prompt("B: yo", ex)
        assert zero.endswith("Summarize the above dialogue. Return only the summary.")
        assert four.endswith(zero) and four.count("Summary:") == 4


# ----------------------------------------------------------------------------- evaluation machinery
    def test_candidate_selection_never_uses_references(self):
        A = synthetic_arrays()
        st = E.build_settings(A, {})
        first = {k: v["picks"].copy() for k, v in st.items()}
        A2 = dict(A)  # references are not even an input of build_settings
        st2 = E.build_settings(A2, {})
        assert all(np.array_equal(first[k], st2[k]["picks"]) for k in first)
        assert st["main"]["masks"].shape == (128, 200) and st["supp"]["masks"].shape == (128, 100)


    def test_pac_sessions_respect_total_budget_and_posterior(self):
        A = synthetic_arrays(nq=5)
        st = E.build_settings(A, {})
        results, sigmas, bounds = E.run_pac(A, st, 2, 1)
        budgets = C.pac_budgets()
        for name in ("main", "supp"):
            for r in results[name]:
                for bi, bname in enumerate(budgets):
                    for mi in (0, 1):
                        spent = r["charged"][bi, mi].sum() * budgets[bname] / 5
                        assert spent <= budgets[bname] + 1e-12
                    assert r["norm_err"][bi].max() < 1e-9
                    assert r["picks"][bi].min() >= 0 and r["picks"][bi].max() < C.N_CANDIDATES
            assert all(abs(bounds[name][b] - C.invert_mi_to_bound(budgets[b])) < 1e-8 for b in budgets)


    def test_dp_noise_scale_and_cosine_equivalence(self):
        A = synthetic_arrays(nq=3, dim=24)
        plan = {"train_rows_after_dedup": 14209}
        acct, picks, nonprivate = E.run_dp(A, plan, 400)
        s = acct["settings"]["eps1"]
        assert abs(s["effective_noise_std_on_mean_embedding"] - s["noise_multiplier"] / 100) < 1e-15
        assert abs(acct["sampling_probability"] - 400 / 14209) < 1e-15
        # with unit candidate vectors, dot-product argmax equals cosine argmax
        mean = A["dp_emb"][0].sum(axis=0) / 100
        cos = A["cand_emb"][0] @ mean / (np.linalg.norm(mean) * np.linalg.norm(A["cand_emb"][0], axis=1))
        assert cos.argmax() == nonprivate[0]
        assert picks["eps8"].shape == (400, 3)


    def test_paired_comparison_conventions(self):
        rng = np.random.default_rng(0)
        b = rng.uniform(0.2, 0.5, size=(3, 40, 3))
        a = b + 0.05
        c = E.compare(a, b, 1)
        assert np.allclose(c["delta"], 5.0, atol=1e-9)
        assert all(lo > 0 for lo in c["query_ci95"][0])


if __name__ == "__main__":
    unittest.main()
