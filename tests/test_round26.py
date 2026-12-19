"""Unit tests for Round 26 (direct PAC vs finite-world Gaussian)."""

import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samsum"))

import round26_core as core  # noqa: E402
import analyze_round26 as an  # noqa: E402
import run_round26 as runner  # noqa: E402

LEGACY = Path("/home/sleep/tianyu/DP-ICL/outputs/esa_replacement/replacement_eval.npz")


def tiny_cache(seed=0, teachers=4, L=3, K=5, D=8):
    """Balanced, complement-paired worlds: all C(4,2)=6 half subsets."""
    rng = np.random.default_rng(seed)
    rows = [r for r in itertools.product([0, 1], repeat=teachers) if sum(r) == teachers // 2]
    masks = np.array(rows, dtype=float)

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    private = unit(rng.normal(size=(L, teachers, D)))
    replacement = unit(rng.normal(size=(L, teachers, D)))
    candidates = unit(rng.normal(size=(L, K, D)))
    rouge = rng.uniform(0.1, 0.6, size=(L, K, 3))
    return masks, private, replacement, candidates, rouge


class Calibration(unittest.TestCase):
    def test_mi_budget(self):
        self.assertAlmostEqual(core.binary_mi_budget(0.6), 0.02013551355068882, places=12)

    def test_two_world_closed_form(self):
        masks = np.array([[1, 0], [0, 1]], dtype=float)
        sq = np.array([[0.0, 9.0], [9.0, 0.0]])
        for t in (0.55, 0.6, 0.8):
            sigma, bound = core.finite_world_sigma(sq, masks, t)
            self.assertAlmostEqual(sigma, 3.0 / (2 * norm.ppf(t)), places=8)
            self.assertAlmostEqual(bound, t, places=8)

    def test_sigma_decreases_with_target(self):
        pb = core.build_problem(tiny_cache(), np.arange(3))
        sig = [core.calibrate(pb, t)["dp_select_fw_sigma"] for t in (0.55, 0.6, 0.7, 0.9)]
        self.assertTrue(all(a > b for a, b in zip(sig, sig[1:])))
        cal = core.calibrate(pb, 0.6)
        for key in ("dp_mean_r17_bound", "dp_mean_fw_bound", "dp_select_fw_bound"):
            self.assertLessEqual(cal[key], 0.6 + 1e-9)

    def test_zero_distance_needs_no_noise(self):
        masks = np.array([[1, 0], [0, 1]], dtype=float)
        sigma, bound = core.finite_world_sigma(np.zeros((2, 2)), masks, 0.6)
        self.assertEqual(sigma, 0.0)
        self.assertEqual(bound, 0.5)

    @unittest.skipUnless(LEGACY.is_file(), "legacy NPZ not present")
    def test_r17_sigma_unchanged(self):
        cache = core.load_cache(LEGACY)
        pb = core.build_problem(cache, np.arange(64))
        self.assertAlmostEqual(core.calibrate(pb, 0.6)["dp_mean_r17_sigma"], 10.725617424374695, places=9)


class ProblemConstruction(unittest.TestCase):
    def test_distances_and_span(self):
        cache = tiny_cache(1)
        pb = core.build_problem(cache, np.arange(3))
        expected = 2.0 * sum((pb.picks[q][:, None] != pb.picks[q][None, :]) for q in range(3))
        np.testing.assert_allclose(pb.sq_select, expected)
        for q in range(3):
            diffs = pb.means[q] - pb.means[q][0]
            B = pb.span_bases[q]
            np.testing.assert_allclose(diffs @ B @ B.T, diffs, atol=1e-10)
            self.assertTrue(set(pb.picks[q]) == set(pb.supports[q]))
        sq = sum(((pb.means[q][:, None] - pb.means[q][None]) ** 2).sum(-1) for q in range(3))
        np.testing.assert_allclose(pb.sq_mean, sq, atol=1e-10)

    @unittest.skipUnless(LEGACY.is_file(), "legacy NPZ not present")
    def test_world_masks_match_legacy(self):
        with np.load(LEGACY) as z:
            np.testing.assert_array_equal(core.world_masks(32, 128, 42).astype(np.uint8), z["masks"])


class Simulation(unittest.TestCase):
    def test_reproducible_and_seed_sensitive(self):
        pb = core.build_problem(tiny_cache(2), np.arange(3))
        a = core.simulate(pb, 0.6, 5, 1)
        b = core.simulate(pb, 0.6, 5, 1)
        c = core.simulate(pb, 0.6, 5, 2)
        np.testing.assert_array_equal(a["session_scores"], b["session_scores"])
        self.assertFalse(np.array_equal(a["attack_conf"], c["attack_conf"]))

    def test_deterministic_methods_constant(self):
        pb = core.build_problem(tiny_cache(3), np.arange(3))
        r = core.simulate(pb, 0.7, 20, 4)
        for name in ("public_centroid", "consensus_then_public"):
            v = r["session_scores"][:, core.METHODS.index(name), 0]
            self.assertLess(np.ptp(v, axis=0).max(), 1e-12)

    def test_attack_respects_bound(self):
        # Empirical Bayes membership success must not exceed the calibrated bound.
        pb = core.build_problem(tiny_cache(5), np.arange(3))
        target = 0.7
        r = core.simulate(pb, target, 600, 11)
        conf = r["attack_conf"].astype(float)
        mean = conf.mean(axis=0)
        se = conf.std(axis=0, ddof=1) / math.sqrt(conf.shape[0])
        self.assertTrue(np.all(mean <= target + 4 * se + 1e-9), (mean.max(), target))

    def test_world_independent_controls(self):
        masks, private, replacement, candidates, rouge = tiny_cache(8)
        pb = core.build_problem((masks, private, replacement, candidates, rouge), np.arange(3))
        for q in range(3):
            counts = np.bincount(pb.picks[q], minlength=candidates.shape[1])
            self.assertEqual(counts[pb.majority_picks[q]], counts.max())
        r = core.simulate(pb, 0.6, 40, 2, keep_full=True)
        i = core.METHODS.index("world_majority_select")
        self.assertLess(np.ptp(r["session_scores"][:, i, 0], axis=0).max(), 1e-12)
        j = core.METHODS.index("support_random_select")
        for q in range(3):
            allowed = {round(float(x), 3) for x in (rouge[q, pb.supports[q], 2] * 100)}
            got = {round(float(x), 3) for x in r["full_scores"][:, q, j, 2]}
            self.assertTrue(got <= allowed, (got, allowed))
        self.assertNotIn("world_majority_select", core.PRIVATE_METHODS)
        self.assertNotIn("support_random_select", core.PRIVATE_METHODS)

    def test_support_variant_releases_consensus_exactly(self):
        masks, private, replacement, candidates, rouge = tiny_cache(6)
        private[0] = replacement[0]  # every world identical on query 0
        pb = core.build_problem((masks, private, replacement, candidates, rouge), np.arange(3))
        self.assertFalse(pb.disputed[0])
        r = core.simulate(pb, 0.6, 10, 3, keep_full=True)
        full = r["full_scores"]
        i_sup = core.METHODS.index("dp_select_fw_support")
        i_np = core.METHODS.index("nonprivate_world_esa")
        np.testing.assert_allclose(full[:, 0, i_sup], full[:, 0, i_np])

    def test_save_and_load_cell(self):
        import tempfile
        pb = core.build_problem(tiny_cache(7), np.arange(3))
        r = core.simulate(pb, 0.6, 3, 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x" / "cell.npz"
            core.save_cell(path, r, {"name": "x", "digest": "abc"})
            arrays, meta = core.load_cell(path)
            np.testing.assert_array_equal(arrays["session_scores"], r["session_scores"])
            self.assertEqual(meta["calibration"]["target"], 0.6)


class AnalysisHelpers(unittest.TestCase):
    def test_twoway_constant(self):
        rng = np.random.default_rng(0)
        lo, hi = an.boot_twoway(np.full((10, 6), 2.5), 200, rng)
        self.assertAlmostEqual(lo, 2.5)
        self.assertAlmostEqual(hi, 2.5)

    def test_twoway_wider_than_session(self):
        rng = np.random.default_rng(1)
        D = rng.normal(size=(200, 1)) * 0.1 + rng.normal(size=(1, 30)) * 2.0
        tw = an.boot_twoway(D, 2000, rng)
        ss = an.boot_mean(D.mean(axis=1), 2000, rng)
        self.assertGreater(tw[1] - tw[0], ss[1] - ss[0])

    def test_compare_reports(self):
        a = {"x": 1.0, "y": {"z": [1, 2]}}
        self.assertTrue(runner.compare_reports(a, a)["exact"])
        b = {"x": 1.0 + 1e-6, "y": {"z": [1, 2]}}
        self.assertFalse(runner.compare_reports(a, b)["exact"])

    def test_digest_depends_on_parameters(self):
        spec = dict(stage="curve", name="curve/t0.600_s1", length=64, target=0.6, seed=1,
                    order="natural", sessions=10, keep_full=False)
        d1 = runner.spec_digest(spec, "abc")
        d2 = runner.spec_digest(dict(spec, sessions=11), "abc")
        d3 = runner.spec_digest(spec, "abd")
        self.assertEqual(len({d1, d2, d3}), 3)

    def test_cell_names_unique(self):
        cfg = runner.load_config()
        for stage in ("main", "curve", "scaling"):
            names = [s["name"] for s in runner.cell_specs(cfg, stage)]
            self.assertEqual(len(names), len(set(names)))

    def test_session_orders(self):
        self.assertEqual(sorted(runner.session_order(101)), list(range(64)))
        self.assertFalse(np.array_equal(runner.session_order(101), runner.session_order(202)))


if __name__ == "__main__":
    unittest.main()
