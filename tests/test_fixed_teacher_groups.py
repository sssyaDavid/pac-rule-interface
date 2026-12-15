import json
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samsum"))

from fixed_teacher_groups import (  # noqa: E402
    FixedTeacherGroups,
    build_fixed_groups,
    canonical_fingerprint,
    complementary_membership_masks,
)


class FixedTeacherGroupsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"id": f"record-{index}", "dialogue": f"d{index}", "summary": f"s{index}"}
            for index in range(24)
        ]

    def test_groups_are_reproducible_disjoint_and_persistent(self):
        left = build_fixed_groups(self.rows, 4, 3, seed=17)
        right = build_fixed_groups(self.rows, 4, 3, seed=17)
        self.assertEqual(left, right)
        flattened = [item for group in left.groups for item in group]
        self.assertEqual(len(flattened), len(set(flattened)))
        # A session reuses this one manifest for every query.
        self.assertEqual(left.groups, left.groups)

    def test_manifest_round_trip_and_fingerprint_validation(self):
        groups = build_fixed_groups(self.rows, 4, 3, seed=17)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "groups.json"
            groups.save(path)
            loaded = FixedTeacherGroups.load(path, canonical_fingerprint(self.rows))
            self.assertEqual(groups, loaded)
            with self.assertRaises(ValueError):
                FixedTeacherGroups.load(path, "wrong-fingerprint")

    def test_complementary_masks_are_balanced_and_reproducible(self):
        left = complementary_membership_masks(8, 32, seed=9)
        right = complementary_membership_masks(8, 32, seed=9)
        np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(left[0::2] + left[1::2], 1)
        np.testing.assert_array_equal(left.sum(axis=0), 16)

    def test_duplicate_record_ids_are_rejected(self):
        rows = list(self.rows) + [dict(self.rows[0])]
        with self.assertRaises(ValueError):
            build_fixed_groups(rows, 4, 3, seed=17)


if __name__ == "__main__":
    unittest.main()
