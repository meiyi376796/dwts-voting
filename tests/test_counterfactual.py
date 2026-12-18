import unittest

import numpy as np

from dwts_voting.contexts import WeekSamples
from dwts_voting.counterfactual import (
    channel_alignment,
    compare_rules,
    controversial_cases,
    finale_rule_comparison,
    perturbation_flips,
)

from support import inference_full


class CounterfactualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimates, cls.weekly, cls.samples = inference_full()

    def test_channel_alignment_orientation(self):
        values = np.array([[0.4, 0.3, 0.2, 0.1]])
        eliminated = np.array([[False, False, False, True]])
        self.assertAlmostEqual(channel_alignment(values, eliminated)[0], 1.0)
        eliminated_best = np.array([[True, False, False, False]])
        self.assertAlmostEqual(channel_alignment(values, eliminated_best)[0], 0.0)

    def test_rule_comparison_difference_ranges(self):
        weekly, _, summary = compare_rules(
            self.samples, "prior_predictive", n_bootstrap=100
        )
        self.assertGreater(len(weekly), 0)
        main = summary.set_index("comparison").equal_season_mean
        self.assertGreater(main["percentage_direct__vs__rank_direct"], 0.05)
        pair = main["percentage_direct__vs__percentage_save"]
        self.assertGreater(pair, 0.3)
        self.assertLess(pair, 0.7)

    def test_multi_elimination_weeks_use_direct_rules_only(self):
        weekly, _, _ = compare_rules(
            self.samples, "prior_predictive", n_bootstrap=10
        )
        multi = weekly[weekly.k_eliminated > 1]
        self.assertGreater(len(multi), 0)
        save_columns = [c for c in weekly.columns if "save" in c]
        self.assertTrue(multi[save_columns].isna().all().all())

    def test_percentage_transfer_symmetry(self):
        _, summary = perturbation_flips(
            self.samples, "prior_predictive", delta=0.01, n_replicates=500
        )
        row = summary.set_index("rule").loc["percentage_direct"]
        self.assertAlmostEqual(row.phi_fan, row.phi_judge, places=9)

    def test_case_counts(self):
        summary, _ = controversial_cases(
            self.samples, self.estimates, regimes=("prior_predictive",)
        )
        jerry = summary.set_index("celebrity_name").loc["Jerry Rice"]
        self.assertEqual(int(jerry["judge_last_weeks_including_ties"]), 3)
        self.assertEqual(int(jerry["judge_last_weeks_unique"]), 2)

    def test_descriptive_finales_are_out_of_rule_comparison(self):
        sample = self.samples[(17, 11)]
        cloud = np.full((3, sample.context.n), 1 / sample.context.n)
        samples = {(17, 11): WeekSamples(sample.context, cloud, cloud)}
        result = finale_rule_comparison(samples)
        self.assertTrue(result.empty)

    def test_bobby_bones_rank_finale_loses_championship(self):
        finales = finale_rule_comparison(
            self.samples, regimes=("prior_predictive",)
        )
        bobby = finales[finales.season.eq(27)].set_index("method")
        self.assertEqual(bobby.loc["rank", "champion_probability"], 0.0)
        self.assertGreater(
            bobby.loc["percentage", "champion_probability"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
