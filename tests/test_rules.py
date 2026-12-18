import unittest
from dataclasses import replace

import numpy as np

from dwts_voting.contexts import prepare_contexts
from dwts_voting.likelihood import event_likelihood
from dwts_voting.rules import (
    combined_scores,
    combine_percentage,
    combine_rank,
    direct_marginals,
    direct_set_probability,
    finale_order_probability,
    judge_zscore,
    resolve_elimination,
    sample_direct,
    sample_save,
    save_elimination_probability,
    season_policy,
)

from support import processed


class DeterministicRuleTests(unittest.TestCase):
    def test_rank_hand_check(self):
        judges = [25, 20, 21, 26]
        fans = [1_100_000, 3_700_000, 3_200_000, 2_000_000]
        result = combine_rank(judges, fans)
        np.testing.assert_allclose(result.judge_rank, [2, 4, 3, 1])
        np.testing.assert_allclose(result.fan_rank, [4, 1, 2, 3])
        np.testing.assert_allclose(result.combined, [6, 5, 5, 4])
        elimination = resolve_elimination(judges, fans, method="rank")
        self.assertEqual(elimination.eliminated, (0,))

    def test_percentage_hand_check(self):
        judges = [29, 28, 30, 30]
        fans = [1_100_000, 3_700_000, 3_200_000, 2_000_000]
        result = combine_percentage(judges, fans)
        np.testing.assert_allclose(
            result.combined,
            [0.178932, 0.304658, 0.288205, 0.228205],
            atol=1e-5,
        )
        self.assertEqual(resolve_elimination(judges, fans).eliminated, (0,))

    def test_judges_choice(self):
        judges = [30, 20, 10]
        fans = [50, 10, 40]
        direct = resolve_elimination(judges, fans)
        choice = resolve_elimination(judges, fans, judges_choice=True)
        self.assertEqual(direct.eliminated, (1,))
        self.assertEqual(choice.danger, (1, 2))
        self.assertEqual(choice.eliminated, (2,))
        self.assertTrue(choice.judges_choice)

    def test_average_ties(self):
        result = combine_rank([30, 20, 20], [100, 100, 50])
        np.testing.assert_allclose(result.judge_rank, [1, 2.5, 2.5])
        np.testing.assert_allclose(result.fan_rank, [1.5, 1.5, 3])

    def test_share_normalisation_and_invalid_inputs(self):
        result = combine_percentage([30, 20, 10], [2, 2, 2], judge_weight=1.0)
        np.testing.assert_allclose(result.fan_share, [1 / 3, 1 / 3, 1 / 3])
        np.testing.assert_allclose(result.combined, [0.5, 1 / 3, 1 / 6])
        with self.assertRaises(ValueError):
            combine_percentage([20, 20], [1, -1])
        with self.assertRaises(ValueError):
            combine_rank([20, np.nan], [1, 1])
        with self.assertRaises(ValueError):
            combine_percentage([20, 20], [1, 1], judge_weight=1.2)

    def test_season_policy_table(self):
        self.assertEqual(season_policy(1).method, "rank")
        self.assertEqual(season_policy(2).mode, "direct")
        self.assertEqual(season_policy(3).method, "percentage")
        self.assertEqual(season_policy(27).method, "percentage")
        self.assertEqual(season_policy(28).mode, "save")
        self.assertEqual(season_policy(31).mode, "save")
        self.assertEqual(season_policy(32).mode, "direct")
        self.assertFalse(season_policy(33).mode_verified)
        self.assertEqual(season_policy(34).tie_policy, "fan_first")


class ProbabilisticRuleTests(unittest.TestCase):
    def test_direct_probability_and_ties(self):
        judges = np.array([29, 28, 30, 30], dtype=float)
        judge_share = judges / judges.sum()
        fans = np.array([[0.11, 0.37, 0.32, 0.20]])
        combined = combined_scores(judge_share, fans, "percentage")
        np.testing.assert_allclose(direct_set_probability(combined, (0,), 1), [1.0])

        tied = np.zeros((1, 3))
        probs = [direct_set_probability(tied, (i,), 1)[0] for i in range(3)]
        np.testing.assert_allclose(probs, [1 / 3] * 3)
        np.testing.assert_allclose(direct_marginals(tied, 1).sum(), 1.0)
        pairs = [
            direct_set_probability(tied, (0, 1), 2)[0],
            direct_set_probability(tied, (0, 2), 2)[0],
            direct_set_probability(tied, (1, 2), 2)[0],
        ]
        np.testing.assert_allclose(pairs, [1 / 3] * 3)
        self.assertEqual(
            direct_set_probability(np.array([[0.1, 0.2, 0.7]]), (2,), 1)[0],
            0.0,
        )

    def test_row_permutation_invariance(self):
        rng = np.random.default_rng(3)
        judges = np.array([0.3, 0.25, 0.25, 0.2])
        fans = rng.dirichlet(np.ones(4), size=50)
        combined = combined_scores(judges, fans, "rank")
        base = direct_set_probability(combined, (1,), 1)
        perm = [2, 1, 3, 0]
        inverse = np.argsort(perm)
        combined_p = combined_scores(judges[perm], fans[:, perm], "rank")
        moved_index = int(np.flatnonzero(inverse == 1)[0])
        moved = direct_set_probability(combined_p, (moved_index,), 1)
        np.testing.assert_allclose(base, moved)

    def test_save_probability_properties(self):
        combined = np.array([[0.9, 0.5, 0.1, 0.7]])
        z = judge_zscore(np.array([0.4, 0.3, 0.2, 0.1]))
        np.testing.assert_allclose(
            save_elimination_probability(combined, z, 2, gamma=0.0), [0.5]
        )
        np.testing.assert_allclose(
            save_elimination_probability(combined, z, 0), [0.0]
        )

        tied = np.array([[0.9, 0.2, 0.2, 0.7]])
        probs = [
            save_elimination_probability(tied, np.zeros(4), i)[0]
            for i in range(4)
        ]
        np.testing.assert_allclose(probs, [0.0, 0.5, 0.5, 0.0])

        rng = np.random.default_rng(11)
        judges = rng.dirichlet(np.ones(6))
        fans = rng.dirichlet(np.ones(6), size=200)
        combined = combined_scores(judges, fans, "rank")
        z = judge_zscore(judges)
        total = sum(save_elimination_probability(combined, z, i) for i in range(6))
        np.testing.assert_allclose(total, np.ones(200), atol=1e-9)

    def test_save_gamma_prefers_low_judge_scores(self):
        combined = np.array([[0.9, 0.8, 0.2, 0.1]])
        z = judge_zscore(np.array([0.4, 0.3, 0.2, 0.1]))
        low = save_elimination_probability(combined, z, 3, gamma=np.log(3))[0]
        high = save_elimination_probability(combined, z, 2, gamma=np.log(3))[0]
        self.assertGreater(low, high)
        self.assertAlmostEqual(low + high, 1.0, places=9)

    def test_finale_order_probability_blocks(self):
        combined = np.array([[0.5, 0.3, 0.2]])
        np.testing.assert_allclose(
            finale_order_probability(combined, (0, 1, 2)), [1.0]
        )
        np.testing.assert_allclose(
            finale_order_probability(combined, (1, 0, 2)), [0.0]
        )
        tied = np.array([[0.4, 0.4, 0.2]])
        np.testing.assert_allclose(
            finale_order_probability(tied, (0, 1, 2)), [0.5]
        )
        np.testing.assert_allclose(
            finale_order_probability(tied, (2, 0, 1)), [0.0]
        )

    def test_sampler_consistency(self):
        rng = np.random.default_rng(5)
        judges = rng.dirichlet(np.ones(5))
        fans = rng.dirichlet(np.ones(5), size=4000)
        combined = combined_scores(judges, fans, "rank")
        u = rng.random((4000, 5))
        mask = sample_direct(combined, 1, "uniform", fans, judges, u)
        np.testing.assert_array_equal(mask.sum(axis=1), np.ones(4000))
        np.testing.assert_allclose(
            mask.mean(axis=0),
            direct_marginals(combined, 1).mean(axis=0),
            atol=0.03,
        )

        rng = np.random.default_rng(9)
        judges = rng.dirichlet(np.ones(4))
        fans = rng.dirichlet(np.ones(4), size=6000)
        combined = combined_scores(judges, fans, "percentage")
        z = judge_zscore(judges)
        u_tie = rng.random((6000, 4))
        u_choice = rng.random(6000)
        picked = sample_save(combined, z, np.log(3), u_tie, u_choice)
        for i in range(4):
            theoretical = save_elimination_probability(
                combined, z, i, np.log(3)
            ).mean()
            self.assertAlmostEqual(
                theoretical, (picked == i).mean(), delta=0.03
            )

    def test_secondary_fan_tie_policy_governs_final_order(self):
        data = processed()
        context = next(
            c
            for c in prepare_contexts(data.panel, data.events)
            if c.event_id == "S34-W11"
        )
        context = replace(
            context,
            judge_share=np.array([0.5, 0.3, 0.2]),
            contestant_ids=["A", "B", "C"],
            finale_order=(2, 1, 0),
        )
        probabilities = np.array([[0.2, 0.3, 0.5]])
        np.testing.assert_equal(event_likelihood(context, probabilities), [1.0])
        flipped = replace(context, finale_order=(0, 1, 2))
        np.testing.assert_equal(event_likelihood(flipped, probabilities), [0.0])

    def test_bobby_bones_finale_rank_changes_champion(self):
        judges = [27, 30, 30, 28.5]
        fans = [0.37, 0.23, 0.21, 0.19]
        rank_result = combine_rank(judges, fans)
        pct_result = combine_percentage(judges, fans)
        self.assertNotEqual(int(rank_result.order[0]), 0)
        self.assertEqual(int(pct_result.order[0]), 0)


if __name__ == "__main__":
    unittest.main()
