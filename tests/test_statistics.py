import unittest

import numpy as np

from dwts_voting.statistics import season_bootstrap_ci


class SeasonBootstrapTests(unittest.TestCase):
    def test_constant_values_give_point_interval(self):
        ci = season_bootstrap_ci(np.full(10, 0.25), 200, np.random.default_rng(0))
        self.assertEqual(ci, (0.25, 0.25))

    def test_fewer_than_two_values(self):
        rng = np.random.default_rng(0)
        self.assertEqual(season_bootstrap_ci(np.array([0.5]), 100, rng), (0.5, 0.5))
        low, high = season_bootstrap_ci(np.array([]), 100, rng)
        self.assertTrue(np.isnan(low) and np.isnan(high))

    def test_matches_manual_resampling(self):
        values = np.array([0.1, 0.4, 0.2, 0.9, 0.3])
        manual = np.random.default_rng(42)
        means = np.empty(500)
        for b in range(500):
            take = manual.integers(0, len(values), size=len(values))
            means[b] = values[take].mean()
        expected = tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))
        ci = season_bootstrap_ci(values, 500, np.random.default_rng(42))
        self.assertEqual(ci, expected)

    def test_interval_is_ordered_and_covers_the_mean(self):
        rng = np.random.default_rng(1)
        values = rng.random(13)
        low, high = season_bootstrap_ci(values, 500, rng)
        self.assertLess(low, high)
        self.assertLessEqual(low, values.mean())
        self.assertGreaterEqual(high, values.mean())


if __name__ == "__main__":
    unittest.main()
