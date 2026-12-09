import unittest

import numpy as np

from dwts_voting.policy import (
    compressed_shares,
    holdout_evaluation,
    policy_analysis,
    select_nu,
)
from dwts_voting.rules import fan_ranks

from support import inference_full


class CompressionTests(unittest.TestCase):
    def test_identity_and_order(self):
        fans = np.array([[0.4, 0.1, 0.25, 0.25]])
        np.testing.assert_allclose(compressed_shares(fans, 1.0), fans)
        compressed = compressed_shares(fans, 0.8)[0]
        np.testing.assert_array_equal(
            fan_ranks(fans), fan_ranks(compressed[None, :])
        )
        ratio = compressed[0] / compressed[1]
        self.assertAlmostEqual(ratio, 4.0**0.8, places=6)
        self.assertAlmostEqual(ratio, 3.0314, places=3)

    def test_simplex_preserved(self):
        rng = np.random.default_rng(0)
        fans = rng.dirichlet(np.ones(6), size=100)
        for nu in (0.6, 0.8, 1.0):
            np.testing.assert_allclose(
                compressed_shares(fans, nu).sum(axis=1), 1.0, atol=1e-12
            )


class PolicySelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.samples = inference_full()
        cls.result = policy_analysis(
            cls.samples, "prior_predictive", nu_grid=(0.8, 1.0)
        )

    def test_stronger_compression_raises_judge_alignment(self):
        table = self.result["scope_table"].set_index(["scope", "nu"])
        dev = table.loc["development"]
        self.assertGreater(
            dev.loc[0.8, "alignment_judge"], dev.loc[1.0, "alignment_judge"]
        )
        self.assertLess(
            dev.loc[0.8, "alignment_fan"], dev.loc[1.0, "alignment_fan"]
        )

    def test_selection_respects_tolerance(self):
        tight = select_nu(self.result["season_table"], tolerance=0.0)
        loose = select_nu(self.result["season_table"], tolerance=0.05)
        self.assertIn(tight["nu_star"], [0.8, 1.0])
        self.assertIn(loose["nu_star"], [0.8, 1.0])
        self.assertLessEqual(loose["nu_star"], tight["nu_star"])

    def test_holdout_evaluation_structure(self):
        evaluation = holdout_evaluation(
            self.result["season_table"], 0.8, n_bootstrap=200
        )
        self.assertIn("delta_alignment_judge_ci", evaluation)
        self.assertGreater(evaluation["n_holdout_seasons"], 5)

    def test_case_seasons_excluded_from_scopes(self):
        dev = self.result["scope_table"]
        dev = dev[dev.scope.eq("development")]
        self.assertTrue((dev.n_seasons <= 18).all())


if __name__ == "__main__":
    unittest.main()
