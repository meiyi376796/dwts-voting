import unittest

import numpy as np

from dwts_voting.contexts import prepare_contexts
from dwts_voting.feasibility import (
    max_entropy_point,
    percentage_share_bounds,
    rank_share_bounds,
    static_rank_baseline,
)
from dwts_voting.likelihood import event_likelihood, mixed_event_probability
from dwts_voting.rules import fan_ranks

from support import processed

JUDGES = np.array([0.5, 0.3, 0.2])


def _context(event_id):
    data = processed()
    return next(
        c for c in prepare_contexts(data.panel, data.events) if c.event_id == event_id
    )


class PercentageBoundTests(unittest.TestCase):
    def test_hand_computed_bounds(self):
        # Constraints: p_2 - p_0 <= 0.3 and p_2 - p_1 <= 0.1 on the simplex.
        bounds = percentage_share_bounds(JUDGES, (2,))
        self.assertTrue(bounds.feasible)
        self.assertEqual(bounds.status, "optimal")
        np.testing.assert_allclose(bounds.lower, [0.0, 0.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(bounds.upper, [1.0, 1.0, 7 / 15], atol=1e-8)

    def test_max_entropy_point_is_uniform_when_unconstrained(self):
        uniform = np.full(3, 1 / 3)
        point = max_entropy_point(uniform, (2,))
        np.testing.assert_allclose(point, uniform, atol=1e-6)

    def test_max_entropy_point_respects_constraints(self):
        point = max_entropy_point(JUDGES, (2,))
        self.assertAlmostEqual(point.sum(), 1.0, places=8)
        self.assertTrue((point >= 0).all())
        self.assertLessEqual(point[2] - point[0], 0.3 + 1e-6)
        self.assertLessEqual(point[2] - point[1], 0.1 + 1e-6)

    def test_bounds_contain_rule_consistent_shares(self):
        context = _context("S05-W09")
        bounds = percentage_share_bounds(context.judge_share, context.eliminated)
        self.assertTrue(bounds.feasible)
        self.assertTrue((bounds.lower <= bounds.upper).all())
        point = max_entropy_point(context.judge_share, context.eliminated)
        self.assertGreater(event_likelihood(context, point[None, :])[0], 0.0)
        rng = np.random.default_rng(0)
        cloud = rng.dirichlet(np.ones(context.n), size=4000)
        good = cloud[event_likelihood(context, cloud) > 0]
        self.assertGreater(len(good), 100)
        self.assertTrue((good >= bounds.lower[None, :] - 1e-6).all())
        self.assertTrue((good <= bounds.upper[None, :] + 1e-6).all())

    def test_percentage_mixed_requires_bottom_three_not_bottom_two(self):
        context = _context("S09-W06")
        self.assertEqual(context.method, "percentage")
        self.assertEqual(context.mode, "mixed")
        self.assertEqual(
            tuple(context.names[i] for i in context.mixed_order),
            ("Melissa Joan Hart", "Louie Vito", "Michael Irvin"),
        )
        judge = np.full(4, 0.25)
        probabilities = np.array([0.05, 0.4, 0.1, 0.45])
        # Judges' exit need not have the second-lowest combined share.
        order = (0, 1, 2)
        probability = mixed_event_probability(
            (probabilities + judge)[None, :], np.zeros(4), order, 0.0
        )[0]
        self.assertGreater(probability, 0)
        bounds = percentage_share_bounds(judge, (0, 1), order)
        self.assertTrue(bounds.feasible)
        self.assertTrue(np.all(probabilities >= bounds.lower - 1e-10))
        self.assertTrue(np.all(probabilities <= bounds.upper + 1e-10))
        self.assertGreater(
            probabilities[1], percentage_share_bounds(judge, (0, 1)).upper[1]
        )
        point = max_entropy_point(judge, (0, 1), order)
        np.testing.assert_allclose(point, np.full(4, 0.25), atol=1e-7)


class RankBoundTests(unittest.TestCase):
    def test_direct_mode_forces_a_unique_ordering(self):
        # Eliminating the judge favourite forces fan ranks (3, 2, 1).
        # Share upper bounds are 1/rank_best; lower bounds are 0 (approached
        # in the limit) except for a forced fan favourite, whose share is
        # at least 1/n.
        for tie_policy in ("uniform", "fan_first"):
            bounds = rank_share_bounds(
                JUDGES, (0,), mode="direct", tie_policy=tie_policy
            )
            self.assertTrue(bounds.feasible)
            np.testing.assert_allclose(bounds.rank_best, [3, 2, 1], atol=1e-8)
            np.testing.assert_allclose(bounds.rank_worst, [3, 2, 1], atol=1e-8)
            np.testing.assert_allclose(bounds.lower, [0.0, 0.0, 1 / 3], atol=1e-8)
            np.testing.assert_allclose(bounds.upper, [1 / 3, 1 / 2, 1.0], atol=1e-8)

    def test_save_mode_unions_danger_pairs(self):
        # Pair {0, 1} forces (3, 2, 1); pair {0, 2} also allows (3, 1, 2)
        # and (2, 1, 3); the union widens the per-contestant rank ranges.
        bounds = rank_share_bounds(JUDGES, (0,), mode="save")
        self.assertTrue(bounds.feasible)
        np.testing.assert_allclose(bounds.rank_best, [2, 1, 1], atol=1e-8)
        np.testing.assert_allclose(bounds.rank_worst, [3, 2, 3], atol=1e-8)
        np.testing.assert_allclose(bounds.lower, [0.0, 0.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(bounds.upper, [1 / 2, 1.0, 1.0], atol=1e-8)

    def test_real_event_bounds_contain_sampled_ranks(self):
        context = _context("S01-W02")
        bounds = rank_share_bounds(
            context.judge_share,
            context.eliminated,
            mode=context.mode,
            tie_policy=context.tie_policy,
        )
        self.assertTrue(bounds.feasible)
        self.assertTrue((bounds.lower <= bounds.upper + 1e-12).all())
        rng = np.random.default_rng(0)
        cloud = rng.dirichlet(np.ones(context.n), size=3000)
        good = cloud[event_likelihood(context, cloud) > 0]
        self.assertGreater(len(good), 50)
        ranks = fan_ranks(good)
        self.assertTrue((ranks >= bounds.rank_best[None, :] - 1e-9).all())
        self.assertTrue((ranks <= bounds.rank_worst[None, :] + 1e-9).all())

    def test_static_rank_baseline_on_real_event(self):
        context = _context("S01-W02")
        mean, acceptance = static_rank_baseline(
            context, draws=2000, rng=np.random.default_rng(0)
        )
        self.assertGreater(acceptance, 0.0)
        self.assertLessEqual(acceptance, 1.0)
        self.assertTrue(np.isfinite(mean).all())
        self.assertAlmostEqual(mean.sum(), 1.0, places=8)


if __name__ == "__main__":
    unittest.main()
