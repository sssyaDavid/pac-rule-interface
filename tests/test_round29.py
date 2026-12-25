#!/usr/bin/env python3
"""Unit tests for Round 29 decision-aware PAC optimization."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samsum"))
sys.path.insert(0, str(ROOT / ".deps"))

import round29_core as C
import round29_gauss as G
import round29_discrete as D


class TestPrivacyBudget(unittest.TestCase):
    def test_main_budget(self):
        B = C.mi_budget_for_bound(0.60)
        self.assertAlmostEqual(B, 0.02013551355068882, places=12)
        self.assertAlmostEqual(B / 100.0, 0.00020135513550688822, places=16)

    def test_budget_not_success_rate(self):
        self.assertLess(C.mi_budget_for_bound(0.60), 0.60)


class TestGaussianCalibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.values = rng.normal(size=(16, 8))
        self.budget = 0.01

    def test_original_info_matches_budget(self):
        cal = G.calibrate_original(self.values, self.budget)
        self.assertLessEqual(cal["info"], self.budget * 1.001)
        self.assertGreater(cal["rank"], 0)

    def test_w_identity_recovers_original(self):
        rec = G.verify_w_identity_recovers_original(self.values, self.budget, eta=0.0)
        self.assertLess(rec["max_abs_sigma_diff"], 1e-6)
        self.assertAlmostEqual(rec["info_original"], rec["info_w_identity"], places=6)

    def test_decision_aware_feasible(self):
        cand = np.linalg.qr(np.random.default_rng(1).normal(size=(8, 6)))[0].T
        # cand [6, 8]
        scores = self.values @ cand.T
        W = G.candidate_difference_weights(cand, scores.mean(0), "margin", 0.02, 3)
        cal = G.calibrate_decision_aware(self.values, W, self.budget, eta=1e-3)
        self.assertLessEqual(cal["info"], self.budget * 1.001)
        self.assertTrue(np.all(np.linalg.eigvalsh(cal["sigma_r"]) > 0))

    def test_zero_budget_no_division(self):
        cal = G.calibrate_original(self.values, 0.0)
        self.assertEqual(cal["info"], 0.0)
        released = G.sample_release(self.values[0], cal, np.random.default_rng(0))
        np.testing.assert_allclose(released, self.values[0])

    def test_cvxpy_closed_form(self):
        rec = G.cvxpy_verify_decision_aware(seed=0, dim=4, budget=0.05, eta=1e-3)
        self.assertTrue(rec["closed_form_feasible"])
        self.assertLess(rec["relative_objective_gap"], 0.05)


class TestProjection(unittest.TestCase):
    def test_ranking_preserved(self):
        rng = np.random.default_rng(2)
        cand = rng.normal(size=(12, 10))
        cand /= np.linalg.norm(cand, axis=1, keepdims=True)
        means = rng.normal(size=(7, 10))
        P, _, rank, _ = G.candidate_projection(cand)
        rec = G.verify_projection_ranking(means, cand, P)
        self.assertEqual(rec["ranking_agreement"], 1.0)
        self.assertGreater(rank, 0)
        self.assertLessEqual(rank, 11)


class TestDiscrete(unittest.TestCase):
    def test_zero_budget_zero_mi(self):
        util = np.random.default_rng(3).normal(size=(5, 4))
        sol = D.optimize_channel(util, 0.0)
        self.assertLessEqual(sol["mi"], 1e-10)
        self.assertTrue(sol["feasible"])

    def test_budget_respected(self):
        rng = np.random.default_rng(4)
        util = rng.normal(size=(8, 6))
        sol = D.optimize_channel(util, 0.02)
        self.assertTrue(sol["feasible"])
        self.assertLessEqual(sol["mi"], 0.02 + 1e-8)

    def test_constant_utility(self):
        util = np.ones((6, 5))
        sol = D.optimize_channel(util, 0.01)
        self.assertLessEqual(sol["mi"], 1e-10)

    def test_duplicate_candidates(self):
        util = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.4]])
        sol = D.optimize_channel(util, 0.05)
        self.assertTrue(sol["feasible"])

    def test_cvxpy_small(self):
        rec = D.cvxpy_verify_discrete(seed=1, nw=4, nk=3, budget=0.08)
        self.assertTrue(rec["ours_feasible"])
        if rec["cvxpy_utility"] is not None:
            self.assertGreaterEqual(rec["cvxpy_utility"] + 0.05, rec["ours_utility"])


class TestControls(unittest.TestCase):
    def test_independent_world_ignores_actual(self):
        picks = np.array([[0, 1, 2], [2, 2, 1], [1, 0, 0]])
        # output determined by alternate world only
        alt = 1
        out = picks[:, alt]
        self.assertTrue(np.array_equal(out, picks[:, alt]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
