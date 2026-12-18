import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from dwts_voting.contexts import prepare_contexts
from dwts_voting.filter import infer, map_parent
from dwts_voting.likelihood import (
    _set_distribution,
    event_likelihood,
    event_scores,
    mixed_event_probability,
    predictive_metrics,
)
from dwts_voting.validation import (
    historical_consistency,
    tune_hyperparameters,
    validation_tables,
)
from dwts_voting.rules import (
    combined_scores,
    direct_marginals,
    fan_ranks,
    random_event_probability,
    sample_direct,
    save_elimination_probability,
)

from support import inference_small, processed


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = processed()
        cls.panel = data.panel
        cls.events = data.events

    def test_cumulative_window_context(self):
        context = next(
            c
            for c in prepare_contexts(self.panel, self.events)
            if c.event_id == "S33-W02"
        )
        self.assertEqual(context.score_weeks, "1+2")
        self.assertEqual(context.k_eliminated, 2)
        idx = context.names.index("Tori Spelling")
        self.assertEqual(context.judge_total[idx], 36.0)

    def test_parent_mapping_keeps_ids(self):
        aligned = map_parent(
            ["A", "B"],
            np.array([[0.8, 0.2], [0.2, 0.8]]),
            ["A", "NEW"],
            1 / 2,
        )
        np.testing.assert_allclose(aligned[:, 1], np.full(2, 0.5))


class LikelihoodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = processed()
        cls.panel = data.panel
        cls.events = data.events

    def _context(self, event_id):
        return next(
            c
            for c in prepare_contexts(self.panel, self.events)
            if c.event_id == event_id
        )

    def test_percentage_hand_check_likelihood(self):
        context = self._context("S05-W09")
        idx = context.names.index("Jennie Garth")
        shares = np.zeros((1, 4))
        shares[0, idx] = 0.11
        others = [i for i in range(4) if i != idx]
        for i, share in zip(others, [0.37, 0.32, 0.20]):
            shares[0, i] = share
        self.assertGreater(event_likelihood(context, shares)[0], 0.999)

    def test_save_likelihood_matches_engine(self):
        context = next(
            c
            for c in prepare_contexts(self.panel, self.events)
            if c.mode == "save" and c.kind == "elimination"
        )
        cloud = np.full((4, context.n), 1.0 / context.n)
        combined = combined_scores(context.judge_share, cloud, context.method)
        expected = save_elimination_probability(
            combined, context.judge_z, context.eliminated[0], gamma=0.0
        )
        np.testing.assert_allclose(event_likelihood(context, cloud), expected)

    def test_unverified_event_likelihood_one(self):
        context = self._context("S17-W11")
        cloud = np.random.default_rng(0).dirichlet(np.ones(context.n), size=50)
        np.testing.assert_allclose(event_likelihood(context, cloud), np.ones(50))
        self.assertFalse(context.in_validation)

    def test_deterministic_tie_policy_matches_sampler(self):
        judge = np.array([0.4, 0.3, 0.2, 0.1])
        fans = np.array([[0.1, 0.2, 0.3, 0.4]])
        combined = combined_scores(judge, fans, "percentage")
        uniforms = np.full((1, 4), 0.5)
        for policy in ("fan_first", "judge_first"):
            context = SimpleNamespace(
                judge_share=judge,
                method="percentage",
                k_eliminated=1,
                tie_policy=policy,
            )
            deterministic = direct_marginals(event_scores(context, fans), 1)
            sampled = sample_direct(
                combined, 1, policy, fans, judge, uniforms
            )
            np.testing.assert_array_equal(deterministic, sampled)

    def test_equal_votes_average_ties_and_judge_baseline_is_id_invariant(self):
        context = self._context("S34-W03")
        probabilities = np.full((1, context.n), 1 / context.n)
        np.testing.assert_allclose(fan_ranks(probabilities), (context.n + 1) / 2)
        first = predictive_metrics(context, probabilities)
        self.assertAlmostEqual(first["baseline_judge_hit"], 0.5)
        permutation = np.arange(context.n - 1, -1, -1)
        flipped = replace(
            context,
            contestant_ids=list(reversed(context.contestant_ids)),
            judge_share=context.judge_share[permutation],
            judge_z=context.judge_z[permutation],
            eliminated=tuple(context.n - 1 - i for i in context.eliminated),
        )
        self.assertEqual(
            first, predictive_metrics(flipped, probabilities[:, permutation])
        )

    def test_verified_mixed_event_joint_rule_and_random_baseline(self):
        context = self._context("S30-W04")
        self.assertEqual(context.mode, "mixed")
        self.assertEqual(
            tuple(context.names[i] for i in context.mixed_order),
            ("Brian Austin Green", "Matt James", "Kenya Moore"),
        )
        result = mixed_event_probability(
            np.array([[0.0, 2.0, 1.0, 3.0]]), np.zeros(4), (0, 1, 2), 0.0
        )
        np.testing.assert_allclose(result, [0.5])
        self.assertEqual(random_event_probability(13, 2, False, 0), 1 / 78)
        score = np.zeros((1, context.n))
        self.assertAlmostEqual(
            sum(_set_distribution(score, context, 0.0).values()), 1.0
        )


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimates, cls.weekly, cls.samples = inference_small()

    def test_estimates_are_simplex_means(self):
        sums = self.estimates.groupby(["season", "week"]).fan_share.sum()
        self.assertTrue(((sums - 1).abs() < 1e-8).all())
        self.assertTrue(
            (self.estimates.fan_lo90 <= self.estimates.fan_share + 1e-9).all()
        )
        self.assertTrue(
            (self.estimates.fan_share <= self.estimates.fan_hi90 + 1e-9).all()
        )

    def test_representative_particle_compatible(self):
        included = self.weekly[self.weekly.in_validation]
        self.assertTrue((included.back_substitution_ok == 1.0).all())
        consistency = historical_consistency(self.weekly)
        self.assertEqual(consistency["consistency_rate"], 1.0)

    def test_predictive_probabilities_valid(self):
        validated = self.weekly.in_validation
        elim = self.weekly[self.weekly.kind.eq("elimination") & validated]
        unvalidated = self.weekly.loc[~validated, "pred_probability"]
        self.assertTrue(unvalidated.isna().all())
        self.assertTrue((elim.pred_probability >= 0).all())
        self.assertTrue((elim.pred_probability <= 1).all())
        self.assertTrue((elim.pred_nll >= 0).all())

    def test_validation_tables_cover_available_periods(self):
        table, _ = validation_tables(self.weekly)
        self.assertTrue(
            {"train_seasons_1_21", "all_seasons"} <= set(table.period)
        )
        self.assertTrue((table.n_events > 0).all())

    def test_finale_random_hit_uses_winner_baseline(self):
        valid = self.weekly.in_validation
        finale = self.weekly[
            self.weekly.kind.isin(["finale", "finale_staged"]) & valid
        ]
        np.testing.assert_allclose(
            finale.baseline_random_hit, 1.0 / finale.n_active
        )
        table, _ = validation_tables(self.weekly)
        for row in table[table.event_scope.eq("finale")].itertuples():
            subset = finale
            if row.period == "train_seasons_1_21":
                subset = subset[subset.season.le(21)]
            elif row.period == "holdout_seasons_22_34":
                subset = subset[subset.season.ge(22)]
            if row.method != "all":
                subset = subset[subset.method.eq(row.method)]
            self.assertAlmostEqual(
                row.random_hit_rate, (1.0 / subset.n_active).mean()
            )

    @staticmethod
    def _filter_test_context():
        return SimpleNamespace(
            season=1,
            week=1,
            event_id="TEST",
            kind="elimination",
            method="percentage",
            mode="direct",
            tie_policy="uniform",
            verified=True,
            in_validation=False,
            constrained=True,
            contestant_ids=["A", "B"],
            names=["A", "B"],
            n=2,
            judge_total=np.array([15.0, 15.0]),
            judge_share=np.array([0.5, 0.5]),
            k_eliminated=1,
            score_weeks="1",
            vote_weeks="1",
            vote_scope="weekly",
            evidence_status="contest_schema",
        )

    def test_filter_retries_empty_initial_cloud(self):
        context = self._filter_test_context()
        with (
            patch("dwts_voting.filter.prepare_contexts", return_value=[context]),
            patch("dwts_voting.filter.predictive_metrics", return_value={}),
            patch(
                "dwts_voting.filter.event_likelihood",
                side_effect=[np.zeros(100), np.ones(100)],
            ) as likelihood,
        ):
            _, weekly, _ = infer(
                pd.DataFrame(),
                pd.DataFrame(),
                beta=0.0,
                rho=0.0,
                kappa=50,
                draws=100,
                seed=1,
                keep_samples=False,
                max_extra_batches=1,
            )
        self.assertEqual(likelihood.call_count, 2)
        self.assertEqual(weekly.iloc[0].n_proposals, 200)
        self.assertEqual(weekly.iloc[0].estimate_status, "conditioned")
        self.assertTrue(weekly.iloc[0].ess_target_met)

    def test_filter_marks_low_ess_at_budget(self):
        context = self._filter_test_context()

        def one_compatible_draw(_context, proposals, gamma=0.0):
            likelihood = np.zeros(len(proposals))
            likelihood[0] = 1.0
            return likelihood

        with (
            patch("dwts_voting.filter.prepare_contexts", return_value=[context]),
            patch("dwts_voting.filter.predictive_metrics", return_value={}),
            patch(
                "dwts_voting.filter.event_likelihood",
                side_effect=one_compatible_draw,
            ),
        ):
            _, weekly, _ = infer(
                pd.DataFrame(),
                pd.DataFrame(),
                beta=0.0,
                rho=0.0,
                kappa=50,
                draws=100,
                seed=1,
                keep_samples=False,
                max_extra_batches=1,
            )
        row = weekly.iloc[0]
        self.assertEqual(row.estimate_status, "conditioned_low_ess")
        self.assertFalse(row.ess_target_met)
        self.assertTrue(row.proposal_budget_exhausted)

    def test_row_order_invariance(self):
        data = processed()
        shuffled = data.panel.sample(frac=1.0, random_state=3)
        estimates2, _, _ = infer(
            shuffled,
            data.events,
            beta=0.6,
            rho=0.5,
            kappa=50,
            draws=3000,
            seed=13,
            keep_prior=500,
            keep_posterior=500,
            seasons=(3, 8),
        )
        merged = self.estimates.merge(
            estimates2,
            on=["season", "week", "contestant_id"],
            suffixes=("", "_2"),
        )
        np.testing.assert_allclose(
            merged.fan_share, merged.fan_share_2, atol=1e-12
        )

    def test_current_outcome_cannot_change_exported_forecast_particles(self):
        data = processed()
        context = next(
            c
            for c in prepare_contexts(data.panel, data.events)
            if c.event_id == "S22-W02"
        )
        context = replace(
            context, in_validation=True, likelihood_one=False
        )
        args = dict(
            beta=1.2,
            rho=0.9,
            kappa=100,
            draws=700,
            seed=202602,
            keep_prior=500,
        )
        low = replace(
            context, eliminated=(int(context.judge_share.argmin()),)
        )
        high = replace(
            context, eliminated=(int(context.judge_share.argmax()),)
        )
        e1, w1, s1 = infer(data.panel, data.events, contexts=[low], **args)
        e2, w2, s2 = infer(data.panel, data.events, contexts=[high], **args)
        self.assertNotEqual(
            w1.extra_batches.iloc[0], w2.extra_batches.iloc[0]
        )
        np.testing.assert_array_equal(
            e1.prior_share.to_numpy(), e2.prior_share.to_numpy()
        )
        np.testing.assert_array_equal(s1[(22, 2)].prior, s2[(22, 2)].prior)

    def test_export_option_does_not_change_filtering(self):
        data = processed()
        contexts = [
            c
            for c in prepare_contexts(data.panel, data.events)
            if c.season == 22
        ]
        args = dict(
            beta=1.2,
            rho=0.5,
            kappa=50,
            draws=500,
            seed=202602,
            contexts=contexts,
        )
        e1, w1, _ = infer(
            pd.DataFrame(), pd.DataFrame(), keep_samples=True, **args
        )
        e2, w2, _ = infer(
            pd.DataFrame(), pd.DataFrame(), keep_samples=False, **args
        )
        pd.testing.assert_frame_equal(e1, e2)
        pd.testing.assert_frame_equal(w1, w2)


class HyperparameterTuningTests(unittest.TestCase):
    @patch("dwts_voting.validation.infer")
    def test_candidates_share_paired_seeds_and_average_metrics(self, mock_infer):
        def fake_infer(panel, events, beta, rho, kappa, seed, **kwargs):
            value = beta + (seed - 11) / 1000.0
            weekly = pd.DataFrame(
                {
                    "in_validation": [True],
                    "kind": ["elimination"],
                    "pred_nll": [value],
                    "pred_hit": [0.5],
                    "danger_coverage": [np.nan],
                    "back_substitution_ok": [1.0],
                    "ess_fraction": [0.5],
                }
            )
            return None, weekly, None

        mock_infer.side_effect = fake_infer
        tuning, selected = tune_hyperparameters(
            pd.DataFrame(), pd.DataFrame(), draws=100, seeds=(11, 22)
        )
        self.assertEqual(len(tuning), 27)
        self.assertEqual(mock_infer.call_count, 54)
        calls_by_candidate = {}
        for call in mock_infer.call_args_list:
            key = tuple(call.kwargs[name] for name in ("beta", "rho", "kappa"))
            calls_by_candidate.setdefault(key, []).append(call.kwargs["seed"])
        self.assertTrue(
            all(seeds == [11, 22] for seeds in calls_by_candidate.values())
        )
        self.assertTrue((tuning.n_seeds == 2).all())
        self.assertIn("train_nll_sd", tuning)
        self.assertIn("train_nll_seed_11", tuning)
        self.assertIn("train_nll_seed_22", tuning)
        self.assertEqual(selected, {"beta": 0.0, "rho": 0.0, "kappa": 25.0})
        best = tuning.iloc[0]
        self.assertAlmostEqual(best.train_nll, 0.0055)


if __name__ == "__main__":
    unittest.main()
