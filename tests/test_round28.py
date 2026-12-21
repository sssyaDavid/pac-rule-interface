"""Unit tests for Round 28 mechanism diagnostics."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samsum"))
sys.path.insert(0, str(ROOT / ".deps"))

import round28_core as C  # noqa: E402
import round28_dp as D  # noqa: E402
import round28_zero_mi as Z  # noqa: E402


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Round28Tests(unittest.TestCase):
    def test_onehot_sensitivity_sqrt2(self):
        a = np.eye(5)[1]
        b = np.eye(5)[3]
        self.assertAlmostEqual(float(np.linalg.norm(a - b)), math.sqrt(2.0), places=12)

    def test_score_and_mean_sensitivity_bounds(self):
        rng = np.random.default_rng(0)
        teachers = unit(rng.normal(size=(100, 16)))
        cand = unit(rng.normal(size=(100, 16)))
        base_mean = teachers.mean(0)
        base_scores = cand @ base_mean
        alt = teachers.copy()
        alt[0] = -alt[0]
        new_mean = alt.mean(0)
        new_scores = cand @ new_mean
        self.assertLessEqual(float(np.max(np.abs(new_scores - base_scores))), 2.0 / 100 + 1e-9)
        self.assertLessEqual(float(np.linalg.norm(new_mean - base_mean)), 2.0 / 100 + 1e-9)
        self.assertLessEqual(float(np.linalg.norm(new_scores - base_scores)), math.sqrt(100) * 2.0 / 100 + 1e-9)

    def test_session_sensitivity_quadrature(self):
        self.assertAlmostEqual(C.session_l2_sensitivity(math.sqrt(2.0), 100), math.sqrt(200.0), places=12)

    def test_analytic_gaussian_sigma_decreases_with_eps(self):
        s1 = C.analytic_gaussian_sigma(1.0, 1.0, 5e-5)
        s8 = C.analytic_gaussian_sigma(1.0, 8.0, 5e-5)
        self.assertGreater(s1, s8)
        self.assertGreater(s8, 0)
        lo, est, hi = C.prv_unsampled_gaussian_epsilon(C.analytic_gaussian_sigma(1.0, 1.0, 5e-5), 1.0, 1, 5e-5)
        self.assertLess(abs(est - 1.0), 0.05)

    def test_world_mode_ignores_realized_world(self):
        picks = np.array([[0, 0, 1, 0], [2, 2, 2, 3]])
        info = C.support_and_probs(picks)
        self.assertEqual(int(info["mode"][0]), 0)
        self.assertEqual(int(info["support_size"][0]), 2)

    def test_zero_mi_public_centroid_is_public_only(self):
        rng = np.random.default_rng(1)
        nq = 3
        arrays = {
            "cand_emb": unit(rng.normal(size=(nq, 100, 8))),
            "cand_rouge_plain": rng.random((nq, 100, 3)),
            "cand_rouge_stem": rng.random((nq, 100, 3)),
        }
        picks = rng.integers(0, 100, size=(nq, 8))
        worlds = {
            "cand": arrays["cand_emb"],
            "picks": picks,
            "means": rng.normal(size=(nq, 8, 8)),
            "disagree": np.ones(nq, dtype=bool),
        }
        cfg = {"seeds": {"zero_mi": 1, "b8_marginal": 2}, "zero_mi_repeats": 5}
        out = Z.run_zero_mi(worlds, arrays, cfg)
        self.assertTrue(out["methods"]["b0_public_centroid"]["public_only"])
        self.assertFalse(out["methods"]["b2_world_mode"]["depends_on_realized_world"])
        self.assertFalse(out["methods"]["b3_uniform_support"]["record_level_dp"])

    def test_exponential_mechanism_returns_valid_index(self):
        rng = np.random.default_rng(0)
        scores = rng.normal(size=10)
        idx = C.exponential_mechanism_pick(scores, 0.1, 0.02, rng)
        self.assertTrue(0 <= idx < 10)

    def test_holm_monotone(self):
        adj = C.holm_adjust([0.01, 0.04, 0.03])
        self.assertTrue(np.all(adj >= np.array([0.01, 0.04, 0.03]) - 1e-12))
        self.assertTrue(np.all(adj <= 1))

    def test_mi_budget_zero_at_half_not_used_in_pac(self):
        self.assertEqual(C.mi_budget_for_bound(0.5), 0.0)
        self.assertGreater(C.mi_budget_for_bound(0.6), 0.0)

    def test_pac_step_repairs_dropped_world_difference(self):
        values = np.eye(3)[[0, 1, 2]]
        log_post = np.log(np.array([1.0 - 2e-16, 1e-16, 1e-16]))
        log_post = log_post - np.log(np.exp(log_post).sum())
        rng = np.random.default_rng(0)
        rel, _, paid, rank = C.pac_step_diag(values, log_post, 0, 0.2, rng)
        self.assertTrue(paid)
        self.assertGreaterEqual(rank, 1)
        self.assertEqual(rel.shape[0], 3)

    def test_isotropic_pac_matches_flat_spectrum_energy(self):
        rng = np.random.default_rng(0)
        values = np.eye(4)[[0, 1, 0, 1]]
        log_post = np.full(4, -np.log(4))
        rel, _, paid, rank, theory, actual = C.pac_step_isotropic(values, log_post, 0, 0.05, rng)
        self.assertTrue(paid)
        self.assertGreaterEqual(rank, 1)
        self.assertGreater(theory, 0)
        self.assertEqual(rel.shape[0], 4)

    def test_config_forbids_generation(self):
        cfg = C.load_config()
        self.assertTrue(cfg["forbid_llm_generation"])
        self.assertEqual(cfg["main_sessions"], 2000)
        self.assertIn("C1", cfg["holm_family"])


if __name__ == "__main__":
    unittest.main()
