import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samsum"))

from aggregation_methods import (  # noqa: E402
    borda_count,
    candidate_self_consistency,
    confidence_weighted,
    cosine_mbr,
    majority_voting,
    mean_embedding,
    reciprocal_rank_fusion,
    soft_voting,
    utility_mbr,
)


class AggregationMethodsTest(unittest.TestCase):
    def setUp(self):
        self.teachers = np.asarray(
            [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float64
        )
        self.candidates = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float64
        )

    def test_cosine_mbr_is_mean_embedding(self):
        mean = mean_embedding(self.teachers, self.candidates)
        mbr = cosine_mbr(self.teachers, self.candidates)
        np.testing.assert_allclose(mean.scores, mbr.scores, atol=1e-12)
        self.assertEqual(mean.selected_index, mbr.selected_index)

    def test_all_reference_free_methods_select_valid_candidate(self):
        results = [
            mean_embedding(self.teachers, self.candidates),
            majority_voting(self.teachers, self.candidates),
            soft_voting(self.teachers, self.candidates, 0.2),
            borda_count(self.teachers, self.candidates),
            reciprocal_rank_fusion(self.teachers, self.candidates),
            confidence_weighted(self.teachers, self.candidates),
            candidate_self_consistency(self.candidates),
        ]
        for result in results:
            self.assertIn(result.selected_index, range(len(self.candidates)))
            self.assertEqual(result.scores.shape, (len(self.candidates),))
            self.assertGreaterEqual(result.top1_top2_margin, 0)

    def test_utility_mbr_averages_teacher_utilities(self):
        utilities = np.asarray([[1.0, 0.0], [0.0, 0.6], [1.0, 0.2]])
        result = utility_mbr(utilities)
        np.testing.assert_allclose(result.scores, utilities.mean(axis=0))
        self.assertEqual(result.selected_index, 0)

    def test_invalid_temperature_is_rejected(self):
        with self.assertRaises(ValueError):
            soft_voting(self.teachers, self.candidates, 0)


if __name__ == "__main__":
    unittest.main()
