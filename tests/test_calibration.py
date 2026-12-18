import math
import unittest

from dwts_voting.calibration import build_synthetic_panel, simulate_calibration


class SimulationCalibrationTests(unittest.TestCase):
    def test_synthetic_panel_structure(self):
        panel, events = build_synthetic_panel(
            {"beta": 0.6, "rho": 0.9, "kappa": 50.0},
            "generative",
            seed=1234,
        )
        self.assertFalse(panel.duplicated(["contestant_id", "week"]).any())
        self.assertEqual(panel.scenario.nunique(), 1)
        non_finale = panel[~panel.is_finale_week]
        self.assertTrue(
            (non_finale.groupby(["season", "week"]).is_eliminated.sum() == 1).all()
        )
        self.assertTrue((panel.true_fan_share > 0).all())
        shares = panel.groupby(["season", "week"]).true_fan_share.sum()
        self.assertTrue(((shares - 1).abs() < 1e-10).all())
        self.assertEqual(len(events), panel.groupby(["season", "week"]).ngroups)
        self.assertTrue(events.in_validation.all())
        s28 = events[(events.season == 28) & (events.kind == "elimination")]
        self.assertTrue((s28["mode"] == "save").all())

    def test_small_recovery_run(self):
        summary, detail, weekly = simulate_calibration(
            {"beta": 0.6, "rho": 0.9, "kappa": 50.0},
            batches=1,
            draws=300,
            seed=4321,
            scenarios=("generative",),
        )
        self.assertEqual(len(summary), 1)
        self.assertEqual(len(weekly), 95)
        self.assertEqual(len(detail), 570)
        row = summary.iloc[0]
        self.assertGreaterEqual(row.coverage_90, 0)
        self.assertLessEqual(row.coverage_90, 1)
        self.assertEqual(row.coverage_se_method, "season_cluster_bootstrap")
        self.assertLessEqual(row.coverage_ci_low, row.coverage_90)
        self.assertLessEqual(row.coverage_90, row.coverage_ci_high)
        self.assertGreater(row.n_independent_simulated_seasons, 1)
        for value in (
            row.coverage_standard_error,
            row.coverage_ci_low,
            row.coverage_ci_high,
        ):
            self.assertTrue(math.isfinite(value))
        self.assertFalse(detail.fan_share.isna().any())


if __name__ == "__main__":
    unittest.main()
