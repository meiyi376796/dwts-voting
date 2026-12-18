import unittest

import numpy as np
import pandas as pd

from dwts_voting.sensitivity import (
    compare_estimates,
    top_configurations,
    validation_sensitivity,
)


class SensitivityTests(unittest.TestCase):
    def test_top_configurations_are_sorted_and_distinct(self):
        tuning = pd.DataFrame(
            {
                "beta": [0.6, 1.2, 0.6, 0.0],
                "rho": [0.5, 0.9, 0.5, 0.0],
                "kappa": [100.0, 50.0, 100.0, 25.0],
                "train_nll": [1.55, 1.54, 1.55, 1.60],
                "train_hit_rate": [0.4, 0.3, 0.4, 0.2],
            }
        )
        configs = top_configurations(tuning, 2)
        self.assertEqual(len(configs), 2)
        self.assertEqual(configs[0]["config_id"], "rank_1")
        self.assertEqual(configs[0]["beta"], 1.2)
        self.assertEqual(configs[1]["kappa"], 100.0)

    def test_ess_scope_excludes_only_unmet_validation_events(self):
        weekly = pd.DataFrame(
            {
                "season": [1, 2],
                "kind": ["elimination", "elimination"],
                "method": ["percentage", "percentage"],
                "mode": ["direct", "direct"],
                "k_eliminated": [1, 1],
                "in_validation": [True, True],
                "ess_target_met": [True, False],
                "pred_hit": [1.0, 0.0],
                "baseline_judge_hit": [0.0, 0.0],
                "baseline_random_hit": [0.5, 0.5],
                "baseline_random_probability": [0.5, 0.5],
                "pred_nll": [0.1, 0.2],
                "baseline_judge_probability": [0.5, 0.5],
                "danger_coverage": [np.nan, np.nan],
                "back_substitution_ok": [1.0, 1.0],
            }
        )
        table = validation_sensitivity(weekly)
        rows = table[
            table.period.eq("all_seasons")
            & table.method.eq("all")
            & table.event_scope.eq("elimination")
        ].set_index("evaluation_scope")
        self.assertEqual(rows.loc["all_events", "n_events"], 2)
        self.assertEqual(rows.loc["ess_target_met", "n_events"], 1)

    def test_estimate_comparison_uses_percentage_points(self):
        keys = {
            "season": [1, 1, 1, 1],
            "week": [1, 1, 2, 2],
            "contestant_id": ["A", "B", "A", "B"],
        }
        reference = pd.DataFrame(
            {**keys, "fan_share": [0.8, 0.2, 0.6, 0.4], "interval_width90": 0.1}
        )
        candidate = pd.DataFrame(
            {**keys, "fan_share": [0.6, 0.4, 0.5, 0.5], "interval_width90": 0.12}
        )
        result = compare_estimates(reference, candidate, "a", "b")
        self.assertEqual(result["n_contestant_weeks"], 4)
        self.assertAlmostEqual(result["mean_abs_share_diff_pp"], 15.0)
        self.assertAlmostEqual(result["max_abs_share_diff_pp"], 20.0)
        self.assertAlmostEqual(result["mean_interval_width_diff_pp"], 2.0)
        self.assertAlmostEqual(result["mean_weekly_spearman"], 1.0)


if __name__ == "__main__":
    unittest.main()
