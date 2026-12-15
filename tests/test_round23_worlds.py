"""World enumeration and aggregation tests for Round 23."""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "banking77"))

from aggregation import (  # noqa: E402
    consensus_or_fallback,
    majority_vote,
    mix_teacher_labels,
)
from world_analysis import (  # noqa: E402
    balanced_half_private_worlds,
    replacement_worlds,
    worlds_for_ratio,
)


class Round23WorldsTest(unittest.TestCase):
    def test_enumerate_all_70_balanced_worlds(self):
        worlds = balanced_half_private_worlds(8)
        self.assertEqual(len(worlds), math.comb(8, 4))
        self.assertEqual(len(worlds), 70)
        self.assertTrue(all(sum(mask) == 4 for mask in worlds))
        encoded = {tuple(mask) for mask in worlds}
        self.assertEqual(len(encoded), 70)

    def test_worlds_are_not_resampled_to_128(self):
        worlds = replacement_worlds(8)
        self.assertEqual(len(worlds["50"]), 70)
        self.assertNotEqual(len(worlds["50"]), 128)
        self.assertEqual(len(worlds["0"]), 1)
        self.assertEqual(len(worlds["25"]), 28)
        self.assertEqual(len(worlds["75"]), 28)
        self.assertEqual(len(worlds["100"]), 1)

    def test_majority_tie_breaks_to_lowest_index(self):
        pred, meta = majority_vote([1, 2, 1, 2], n_classes=4)
        self.assertEqual(pred, 1)
        self.assertEqual(meta["support"], 2)
        high, _ = majority_vote([1, 2, 1, 2], n_classes=4, tie_break="highest_index")
        self.assertEqual(high, 2)

    def test_consensus_fallback(self):
        pred, ok = consensus_or_fallback([3, 3, 3], public_fallback=0)
        self.assertTrue(ok)
        self.assertEqual(pred, 3)
        pred, ok = consensus_or_fallback([1, 2, 1], public_fallback=0)
        self.assertFalse(ok)
        self.assertEqual(pred, 0)

    def test_mix_teachers(self):
        mixed = mix_teacher_labels([1, 0, 1], [7, 7, 7], [0, 0, 0])
        self.assertEqual(mixed, [7, 0, 7])

    def test_ratio_world_counts(self):
        self.assertEqual(len(worlds_for_ratio(8, 0)), 1)
        self.assertEqual(len(worlds_for_ratio(8, 2)), math.comb(8, 2))
        self.assertEqual(len(worlds_for_ratio(8, 4)), 70)
        self.assertEqual(len(worlds_for_ratio(8, 8)), 1)

    def test_smoke_four_teachers_half_worlds(self):
        worlds = balanced_half_private_worlds(4)
        self.assertEqual(len(worlds), math.comb(4, 2))
        self.assertTrue(all(sum(mask) == 2 for mask in worlds))


if __name__ == "__main__":
    unittest.main()
