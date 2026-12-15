"""Round 24 budget planner tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "banking77"))

from run_round24 import plan_budget  # noqa: E402


class BudgetPlannerTest(unittest.TestCase):
    def test_refuses_impossible_third_seed_when_rate_low(self):
        config = {
            "max_hours": 3,
            "target_hours": 3,
            "analysis_reserve_hours": 0.5,
            "independent_queries": 200,
            "independent_seed_pairs": [
                {"shard_seed": 101, "mapping_seed": 1001, "name": "seed101"},
                {"shard_seed": 202, "mapping_seed": 2002, "name": "seed202"},
                {"shard_seed": 303, "mapping_seed": 3003, "name": "seed303"},
            ],
            "min_independent_seeds": 2,
            "run_m3_extra_public_demos": True,
            "run_m8_mapping_instruction": True,
            "optional_rule_025": True,
            "optional_third_seed": True,
            "smoke": False,
        }
        plan = plan_budget(config, rate_per_min=2.0)
        self.assertGreaterEqual(len(plan["usable_seed_pairs"]), 1)
        self.assertLessEqual(plan["estimated_gpu_hours"], 3.0)
        # Should shrink queries rather than invent a 24h plan
        for pair in plan["usable_seed_pairs"]:
            self.assertLessEqual(pair["queries"], 200)

    def test_smoke_keeps_tiny_queries(self):
        config = {
            "max_hours": 1,
            "target_hours": 1,
            "analysis_reserve_hours": 0.1,
            "independent_queries": 4,
            "independent_seed_pairs": [
                {"shard_seed": 101, "mapping_seed": 1001, "name": "seed101"},
            ],
            "min_independent_seeds": 1,
            "run_m3_extra_public_demos": False,
            "run_m8_mapping_instruction": False,
            "optional_rule_025": False,
            "optional_third_seed": False,
            "smoke": True,
        }
        plan = plan_budget(config, rate_per_min=10.0)
        self.assertEqual(plan["usable_seed_pairs"][0]["queries"], 4)


if __name__ == "__main__":
    unittest.main()
