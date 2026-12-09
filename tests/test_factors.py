import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import dwts_voting.factors as factors
from dwts_voting.factors import (
    build_factor_frame,
    channel_comparison,
    fit_channel,
    industry_groups,
    partner_experience,
    placement_model,
)
from dwts_voting.season_paths import (
    all_season_paths,
    season_backward_paths,
)

from support import inference_factor, processed


class PartnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = processed()

    def test_experience_counts_prior_seasons_and_aliases(self):
        info = partner_experience(self.data.contestants)
        merged = info.merge(
            self.data.contestants[
                ["contestant_id", "season", "ballroom_partner"]
            ],
            on="contestant_id",
        )
        self.assertTrue((merged.pro_experience >= 0).all())
        firsts = merged.sort_values("season").groupby("partner_id").first()
        self.assertTrue((firsts.pro_experience == 0).all())
        partners = set(info.partner_id.unique())
        self.assertIn("Val Chmerkovskiy", partners)
        self.assertNotIn("Valentin Chmerkovskiy", partners)

    def test_industry_grouping(self):
        mapping = industry_groups(self.data.contestants)
        self.assertEqual(mapping["Actor/Actress"], "Actor/Actress")


class SeasonPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.samples = inference_factor()

    def test_paths_follow_lineups(self):
        paths = season_backward_paths(
            self.samples, 5, n_paths=25, beta=0.6, rho=0.5, kappa=50, seed=1
        )
        for week, array in paths.items():
            sample = self.samples[(5, week)]
            self.assertEqual(array.shape[1], len(sample.contestant_ids))
            np.testing.assert_allclose(array.sum(axis=1), 1.0, atol=1e-8)
            self.assertTrue(
                np.isin(array[:, 0], sample.posterior[:, 0]).all()
            )

    def test_paths_are_persistent(self):
        paths = season_backward_paths(
            self.samples, 5, n_paths=50, beta=0.6, rho=0.5, kappa=50, seed=2
        )
        weeks = sorted(paths)
        correlations = []
        for previous, current in zip(weeks, weeks[1:]):
            previous_ids = self.samples[(5, previous)].contestant_ids
            current_ids = self.samples[(5, current)].contestant_ids
            shared = [cid for cid in previous_ids if cid in current_ids]
            if not shared:
                continue
            previous_index = [previous_ids.index(cid) for cid in shared]
            current_index = [current_ids.index(cid) for cid in shared]
            left = paths[previous][:, previous_index].ravel()
            right = paths[current][:, current_index].ravel()
            correlations.append(np.corrcoef(left, right)[0, 1])
        self.assertGreater(np.mean(correlations), 0.3)


class MixedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = processed()
        _, _, cls.samples = inference_factor()
        cls.paths = all_season_paths(
            cls.samples, n_paths=4, beta=0.6, rho=0.5, kappa=50, seed=3
        )
        cls.frame = build_factor_frame(
            cls.data.panel,
            cls.data.contestants,
            cls.paths,
            cls.samples,
            n_paths_used=4,
        )

    def test_frame_scales_positive(self):
        self.assertGreater(self.frame.scale_judge, 0)
        self.assertGreater(self.frame.scale_fan, 0)
        expected = self.data.panel[self.data.panel.season.between(3, 12)]
        self.assertEqual(len(self.frame.rows), len(expected))

    def test_channel_fit_and_age_penalty(self):
        judge = fit_channel(self.frame, path_index=0, channel="judge")
        fan = fit_channel(self.frame, path_index=0, channel="fan")
        self.assertTrue(judge.converged)
        self.assertTrue(fan.converged)
        self.assertTrue(np.isfinite(judge.params).all())
        self.assertGreater(judge.variance_residual, 0)
        self.assertLess(judge.params["age10"], fan.params["age10"])

    def test_channel_bootstrap_diagnostics_account_for_replicates(self):
        table, _ = channel_comparison(self.frame, n_bootstrap=2, seed=4)
        self.assertTrue((table.n_bootstrap_requested == 2).all())
        self.assertTrue(
            (
                table.n_bootstrap_ok + table.n_bootstrap_failed
                == table.n_bootstrap_requested
            ).all()
        )

    def test_season_exclusion_filter(self):
        frame = build_factor_frame(
            self.data.panel,
            self.data.contestants,
            self.paths,
            self.samples,
            n_paths_used=1,
            exclude_seasons=(5,),
        )
        self.assertFalse(frame.rows.season.eq(5).any())

    def test_placement_model(self):
        table = placement_model(self.data.contestants, n_bootstrap=10)
        age = table.set_index("term").loc["age10"]
        self.assertLess(age.coefficient, 0)
        self.assertLessEqual(age.ci_low, age.ci_high)
        self.assertTrue(table.point_converged.all())
        self.assertTrue((table.n_bootstrap_ok > 0).all())
        self.assertTrue(
            (
                table.n_bootstrap_ok + table.n_bootstrap_failed
                == table.n_bootstrap_requested
            ).all()
        )

    def test_hessian_warning_requires_cross_optimizer_agreement(self):
        def result(age, llf=-10.0):
            return SimpleNamespace(
                converged=True,
                params=pd.Series({"age10": age, "Group Var": 0.1}),
                fe_params=pd.Series({"age10": age}),
                cov_re=pd.DataFrame([[0.1]]),
                scale=0.2,
                llf=llf,
            )

        def model_for(fit_result):
            def fit(**kwargs):
                warnings.warn(
                    "The Hessian matrix at the estimated parameter values "
                    "is not positive definite."
                )
                return fit_result

            return SimpleNamespace(fit=fit)

        data = pd.DataFrame({"partner_id": ["a"]})
        agreed = [model_for(result(-0.1)), model_for(result(-0.1))]
        with patch("dwts_voting.factors.smf.mixedlm", side_effect=agreed):
            fit = factors._fit_mixedlm_stable("y ~ age10", data)
        self.assertIsNotNone(fit.result)
        self.assertEqual(fit.attempts, 2)
        self.assertIn(
            "hessian_warning_cross_optimizer_agreement", fit.warning_flags
        )

        disagreed = [
            model_for(result(-0.1)),
            model_for(result(0.2)),
            model_for(result(0.2)),
        ]
        with patch("dwts_voting.factors.smf.mixedlm", side_effect=disagreed):
            fit = factors._fit_mixedlm_stable("y ~ age10", data)
        self.assertIsNone(fit.result)
        self.assertEqual(fit.failure, "optimizer_disagreement")

    def test_placement_model_excludes_failed_bootstrap_fits(self):
        result = SimpleNamespace(
            params=pd.Series({"Intercept": 0.5, "age10": -0.1}),
            cov_re=pd.DataFrame([[0.01]]),
            scale=0.1,
        )
        point = SimpleNamespace(
            result=result,
            optimizer="lbfgs",
            attempts=1,
            warning_flags=(),
            failure="",
        )
        failed = SimpleNamespace(
            result=None,
            optimizer="",
            attempts=3,
            warning_flags=(),
            failure="bfgs_not_converged",
        )
        with patch(
            "dwts_voting.factors._fit_mixedlm_stable",
            side_effect=[point, failed, failed],
        ) as fit_mock:
            table = placement_model(self.data.contestants, n_bootstrap=2)
        self.assertIn("C(season)", fit_mock.call_args_list[0].args[0])
        for call in fit_mock.call_args_list[1:]:
            self.assertIn("C(bootstrap_season)", call.args[0])
            self.assertEqual(call.args[1].bootstrap_season.nunique(), 34)
        self.assertTrue(table.ci_low.isna().all())
        self.assertTrue(table.ci_high.isna().all())
        self.assertEqual(set(table.n_bootstrap_ok), {0})
        self.assertEqual(set(table.n_bootstrap_failed), {2})
        self.assertEqual(set(table.bootstrap_ci_status), {"unavailable"})
        self.assertEqual(
            set(table.bootstrap_failure_reasons), {"bfgs_not_converged:2"}
        )

    def test_placement_model_rejects_unstable_point_fit(self):
        failed = SimpleNamespace(
            result=None,
            optimizer="",
            attempts=3,
            warning_flags=(),
            failure="bfgs_nonpositive_hessian",
        )
        with patch(
            "dwts_voting.factors._fit_mixedlm_stable", return_value=failed
        ):
            with self.assertRaisesRegex(RuntimeError, "Hessian-stable"):
                placement_model(self.data.contestants, n_bootstrap=0)


if __name__ == "__main__":
    unittest.main()
