"""Round 24 matched-control and audit unit tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "banking77"))

from aggregation import majority_vote  # noqa: E402
from analyze_round24 import evaluate_setting_d_records, holm_correct  # noqa: E402
from audit_round23_cache import audit_and_diagnose  # noqa: E402
from label_mapping import business_rule_remap  # noqa: E402
from run_round24 import exclude_round23_queries, plan_budget  # noqa: E402
from world_analysis import worlds_for_ratio  # noqa: E402


def _fake_teacher(label_id: int, n_classes: int = 10) -> dict:
    scores = [-10.0] * n_classes
    scores[label_id] = 0.0
    import numpy as np
    arr = np.asarray(scores)
    shifted = arr - arr.max()
    probs = np.exp(shifted)
    probs = probs / probs.sum()
    return {
        "label_id": label_id,
        "scores": scores,
        "probs": probs.tolist(),
        "generation": "",
        "parsed_label": label_id,
        "invalid_generation": False,
        "demo_ids": [f"id_{label_id}"],
    }


def _fake_record(gold: int, pub: list[int], priv: list[int], remap: dict) -> dict:
    n = 10
    return {
        "query_id": f"q{gold}",
        "query_text": f"text{gold}",
        "gold_label": gold,
        "gold_label_original": int(remap["old_from_new"][gold]) if remap else gold,
        "zero_shot": _fake_teacher(gold, n),
        "public_teachers": [_fake_teacher(x, n) for x in pub],
        "private_teachers": [_fake_teacher(x, n) for x in priv],
        "d_baselines": {
            "D1_zero_shot_natural": _fake_teacher(0, n),
            "D6_natural_plus_updated_lookup": {**_fake_teacher(gold, n), "mapped_label_id": gold},
            "D7_updated_public_matched_volume": [_fake_teacher(x, n) for x in priv],
        },
        "remap": remap,
        "membership_changes_gold": False,
        "setting": "D",
        "variant": "rule_0.5",
    }


class Round24ControlsTest(unittest.TestCase):
    def test_worlds_70(self):
        self.assertEqual(len(worlds_for_ratio(8, 4)), 70)

    def test_remap_reproducible(self):
        a = business_rule_remap(10, 0.5, 1001)
        b = business_rule_remap(10, 0.5, 1001)
        self.assertEqual(a["new_from_old"], b["new_from_old"])
        self.assertTrue(a["bijective"])

    def test_evaluate_matched_controls_fixture(self):
        remap = business_rule_remap(10, 0.5, 42)
        # Public always predicts 0, private predicts gold → private gain
        records = [
            _fake_record(gold=g, pub=[0] * 8, priv=[g] * 8, remap=remap)
            for g in range(10)
        ]
        # Fix gold_label_original for identity-ish evaluation
        for r in records:
            r["gold_label_original"] = r["gold_label"]
        out = evaluate_setting_d_records(records, "fixture", bootstrap_n=200, seed=0)
        self.assertEqual(out["summary"]["queries"], 10)
        self.assertGreater(out["summary"]["accuracy"]["M5"], out["summary"]["accuracy"]["M2"])
        self.assertIn("M5_minus_M2", out["summary"]["comparisons"])

    def test_holm(self):
        adjusted = holm_correct([0.01, 0.04, 0.03])
        self.assertEqual(len(adjusted), 3)
        self.assertTrue(all(0 <= x <= 1 for x in adjusted))

    def test_exclude_round23_ids(self):
        rows = [{"id": "train_1", "text": "a"}, {"id": "train_2", "text": "b"}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dataset_manifest.json").write_text(
                json.dumps({"ids": {"queries": ["train_1"]}}), encoding="utf-8"
            )
            # no D caches → only manifest ban
            kept = exclude_round23_queries(rows, root)
            self.assertEqual([r["id"] for r in kept], ["train_2"])

    def test_audit_does_not_overwrite_round23(self):
        round23 = REPO / "outputs" / "banking77" / "round23"
        if not (round23 / "COMPLETED").exists():
            self.skipTest("Round23 outputs missing")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "round24"
            audit = audit_and_diagnose(round23, out)
            self.assertTrue((out / "protocol_audit.md").exists())
            self.assertFalse((round23 / "phase1_audit.json").exists())
            self.assertIn("recomputed", audit)
            # Point estimate should match +4pp
            self.assertAlmostEqual(audit["recomputed"]["private_gain_pp"], 4.0, places=6)


class Round24BudgetTest(unittest.TestCase):
    def test_plan_prefers_two_seeds(self):
        config = {
            "max_hours": 11,
            "target_hours": 10,
            "analysis_reserve_hours": 0.5,
            "independent_queries": 150,
            "independent_seed_pairs": [
                {"shard_seed": 101, "mapping_seed": 1001, "name": "seed101"},
                {"shard_seed": 202, "mapping_seed": 2002, "name": "seed202"},
                {"shard_seed": 303, "mapping_seed": 3003, "name": "seed303"},
            ],
            "min_independent_seeds": 2,
            "run_m3_extra_public_demos": False,
            "run_m8_mapping_instruction": False,
            "optional_rule_025": False,
            "optional_third_seed": True,
            "smoke": False,
        }
        plan = plan_budget(config, rate_per_min=2.4)
        self.assertGreaterEqual(len(plan["usable_seed_pairs"]), 2)
        self.assertLessEqual(plan["estimated_gpu_hours"], 10.5)


if __name__ == "__main__":
    unittest.main()
