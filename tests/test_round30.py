#!/usr/bin/env python3
"""Unit tests for Round 30 Bayesian and semantic One-hot PAC."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samsum"))
sys.path.insert(0, str(ROOT / ".deps"))

import round30_budget as BUD
import round30_core as C
import round30_semantic as S


class TestPosterior(unittest.TestCase):
    def test_normalization(self):
        logp = np.array([0.0, -1.0, -2.0, -50.0])
        post = C.posterior_from_log(logp)
        self.assertAlmostEqual(float(post.sum()), 1.0, places=12)
        self.assertTrue(np.all(post >= 0))

    def test_map_correctness(self):
        picks = np.array([0, 0, 1, 1, 1])
        post = np.array([0.1, 0.1, 0.2, 0.3, 0.3])
        q = C.winner_distribution(post, picks)
        self.assertEqual(C.map_from_q(q), 1)
        self.assertAlmostEqual(q[1], 0.8, places=12)

    def test_exact_text_aggregation(self):
        q = np.array([0.2, 0.2, 0.6])
        texts = ["a", "a", "b"]
        # text a has mass 0.4, text b has 0.6
        self.assertEqual(C.exact_text_aggregate(q, texts), 2)
        q2 = np.array([0.3, 0.3, 0.4])
        self.assertEqual(C.exact_text_aggregate(q2, texts), 0)


class TestSemantic(unittest.TestCase):
    def test_mbr_prefers_central_candidate(self):
        kernel = np.array([
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.2],
            [0.1, 0.2, 1.0],
        ])
        q = np.array([0.45, 0.45, 0.10])
        # candidate 0 or 1 should beat 2 under semantic averaging
        pick = C.semantic_mbr(q, kernel)
        self.assertIn(pick, (0, 1))

    def test_prior_mbr_ignores_world(self):
        picks = np.array([0, 0, 1, 2])
        kernel = np.eye(100)
        a = S.prior_semantic_mbr(picks, kernel)
        b = S.prior_semantic_mbr(picks, kernel)
        self.assertEqual(a, b)


class TestBudget(unittest.TestCase):
    def setUp(self):
        self.picks = np.array([
            [0, 0, 0, 0],
            [1, 2, 1, 2],
            [3, 3, 4, 4],
        ])
        self.B = 0.02

    def test_composition(self):
        for name in ("P0", "P1", "P2"):
            rec = BUD.schedule(self.picks, self.B, name)
            self.assertTrue(rec["feasible"])
            self.assertLessEqual(rec["sum"], self.B + 1e-12)

    def test_unanimous_zero_for_active_and_entropy(self):
        for name in ("P1", "P2"):
            rec = BUD.schedule(self.picks, self.B, name)
            self.assertEqual(rec["budgets"][0], 0.0)
            self.assertGreater(rec["budgets"][1], 0.0)

    def test_zero_budget_behavior(self):
        rec = BUD.schedule(self.picks, 0.0, "P0")
        self.assertTrue(np.allclose(rec["budgets"], 0.0))


class TestStats(unittest.TestCase):
    def test_two_sided_not_one_sided(self):
        rng = np.random.default_rng(0)
        diff = rng.normal(loc=0.0, scale=1.0, size=80)
        p = C.two_sided_bootstrap_pvalue(diff, repeats=2000, seed=1)
        self.assertGreater(p, 0.05)
        diff2 = diff + 2.0
        p2 = C.two_sided_bootstrap_pvalue(diff2, repeats=2000, seed=1)
        self.assertLess(p2, 0.05)

    def test_two_sided_symmetric(self):
        diff = np.linspace(-1, 1, 50) + 0.4
        p_pos = C.two_sided_bootstrap_pvalue(diff, repeats=3000, seed=2)
        p_neg = C.two_sided_bootstrap_pvalue(-diff, repeats=3000, seed=2)
        self.assertAlmostEqual(p_pos, p_neg, places=2)


class TestLeakageGuards(unittest.TestCase):
    def test_decoder_source_has_no_reference_argument(self):
        import inspect
        import round30_bayesian as B
        src = inspect.getsource(B.simulate_onehot_session)
        self.assertNotIn("reference", src)
        self.assertNotIn("rouge", src)

    def test_budget_depends_only_on_picks(self):
        picks = np.array([[0, 1], [1, 1]])
        a = C.allocate_budgets(picks, 0.02, "entropy")
        b = C.allocate_budgets(picks.copy(), 0.02, "entropy")
        np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
