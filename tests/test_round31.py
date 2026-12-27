#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samsum"))
sys.path.insert(0, str(ROOT / ".deps"))

import round30_core as C30
import round31_core as C
import round31_voi as VOI


class TestChangeAccounting(unittest.TestCase):
    def test_wrong_to_wrong_is_not_correct_gain(self):
        rec = C.classify_change(1, 2, 0, "a", "b", "z", True)
        self.assertEqual(rec["wrong_to_wrong"], 1.0)
        self.assertEqual(rec["wrong_to_correct"], 0.0)
        self.assertEqual(rec["correct_to_wrong"], 0.0)

    def test_net_gain_identity_on_toy(self):
        rec = C.classify_change(1, 0, 0, "a", "z", "z", True)
        net = rec["wrong_to_correct"] - rec["correct_to_wrong"]
        fid_gap = 1.0 - 0.0
        self.assertEqual(net, fid_gap)

    def test_correct_to_wrong(self):
        rec = C.classify_change(0, 1, 0, "z", "a", "z", True)
        self.assertEqual(rec["correct_to_wrong"], 1.0)
        self.assertEqual(rec["wrong_to_wrong"], 0.0)


class TestPosteriorAndMAP(unittest.TestCase):
    def test_posterior_normalizes(self):
        log_post = np.array([-1.0, -2.0, -3.0])
        post = C30.posterior_from_log(log_post)
        self.assertAlmostEqual(float(post.sum()), 1.0, places=12)
        self.assertTrue(np.all(post > 0))

    def test_map_is_mode(self):
        q = np.zeros(100)
        q[3] = 0.2
        q[7] = 0.8
        self.assertEqual(C30.map_from_q(q), 7)


class TestVOI(unittest.TestCase):
    def test_zero_budget_voi(self):
        picks = np.array([0, 0, 1, 1])
        rec = VOI.two_winner_analytic_voi(picks, 0.01)
        self.assertIsNotNone(rec)
        self.assertGreaterEqual(rec["voi"], -1e-8)

    def test_dp_beats_or_matches_greedy_on_nonconcave(self):
        values = np.array([
            [0.0, 0.5, 0.6, 0.61],
            [0.0, 0.1, 0.4, 0.9],
        ])
        alloc, obj = VOI.dp_allocate(values, 3)
        greedy = VOI.greedy_allocate(values, 3)
        gobj = sum(values[q, greedy[q]] for q in range(2))
        self.assertGreaterEqual(obj + 1e-12, gobj)
        self.assertLessEqual(int(alloc.sum()), 3)

    def test_allocation_respects_budget(self):
        w = np.array([0.0, 1.0, 3.0])
        active = np.array([False, True, True])
        b, fb = VOI.allocate_proportional(w, 0.02, active)
        self.assertFalse(fb)
        self.assertAlmostEqual(float(b.sum()), 0.02, places=12)
        self.assertEqual(b[0], 0.0)

    def test_real_voi_nonnegative_and_no_hidden_world_argument(self):
        data = C.load_experiment()
        B = C.mi_budget_for_bound(0.60)
        rng = np.random.default_rng(31099)
        q = 90
        rec = VOI.estimate_query_voi(data, q, B / 100.0, 16, rng)
        self.assertGreaterEqual(rec["voi"], -1e-12)
        self.assertGreaterEqual(rec["gain_min"], -1e-12)
        self.assertNotIn("world", rec)

    def test_two_winner_analytic_near_mc(self):
        data = C.load_experiment()
        B = C.mi_budget_for_bound(0.60)
        rng = np.random.default_rng(7)
        found = False
        for q in range(100):
            if C.winner_stats(data["picks"][q])["winner_count"] == 2:
                ana = VOI.two_winner_analytic_voi(data["picks"][q], B)
                mc = VOI.estimate_query_voi(data, q, B, 120, rng)
                self.assertLess(abs(ana["voi"] - mc["voi"]), 0.03)
                found = True
                break
        self.assertTrue(found)


class TestStats(unittest.TestCase):
    def test_two_sided(self):
        diff = np.random.default_rng(0).normal(size=60)
        p = C.two_sided_bootstrap_pvalue(diff, repeats=1500, seed=1)
        self.assertGreater(p, 0.05)

    def test_budget_constant(self):
        B = C.mi_budget_for_bound(0.60)
        self.assertAlmostEqual(B, 0.02013551355068882, places=14)
        self.assertAlmostEqual(math.log(2) - C.mi_budget_for_bound(0.60) + B, math.log(2), places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
