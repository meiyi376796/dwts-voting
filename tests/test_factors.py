import unittest

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

import dwts_voting.factors as factors
from dwts_voting.event_evidence import TEMPORARY_PARTNER_WEEKS
from dwts_voting.factors import (
    build_factor_frame,
    fit_channels,
    fit_placements,
    industry_groups,
    partner_experience,
)
from dwts_voting.reml import REMLDesign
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
        eligible = [
            sample.context
            for key, sample in self.samples.items()
            if sample.context.vote_scope == "weekly"
            and not (
                sample.context.likelihood_one
                and sample.context.kind != "none"
            )
            and key not in TEMPORARY_PARTNER_WEEKS
        ]
        self.assertEqual(
            len(self.frame.rows), sum(context.n for context in eligible)
        )

    def test_channel_fit_and_age_penalty(self):
        design = factors._channel_design(self.frame)
        judge = design.fit("judge")
        fan = design.fit("fan", 0)
        self.assertTrue(judge.converged)
        self.assertTrue(fan.converged)
        self.assertTrue(np.isfinite(judge.params).all())
        self.assertGreater(judge.variance_residual, 0)
        self.assertLess(judge.params["age10"], fan.params["age10"])

    def test_channel_bootstrap_diagnostics_account_for_replicates(self):
        table = fit_channels(self.frame, n_bootstrap=2, seed=4).coefficients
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
        table = fit_placements(self.data.contestants, n_bootstrap=10)[0]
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

    def test_duplicate_season_copies_preserve_shared_partner_and_separate_weeks(
        self,
    ):
        resampled = factors._bootstrap_frame(
            self.frame, np.array([5, 5, 7]), np.random.default_rng(17)
        )
        rows = resampled.rows
        self.assertEqual(rows.week_block.nunique(), 3)
        for _, block in rows[rows.season.eq(5)].groupby("contestant_id"):
            self.assertEqual(block.partner_id.nunique(), 1)
            self.assertEqual(block.cs_id.nunique(), 2)
        original = (
            self.frame.rows.set_index("contestant_id").partner_id.to_dict()
        )
        self.assertEqual(
            rows.partner_id.to_list(),
            rows.contestant_id.map(original).to_list(),
        )

    def test_sparse_reml_coefficients_equal_dense_gls_at_fitted_variances(self):
        rng = np.random.default_rng(11)
        groups = np.repeat(np.arange(10), 5)
        z = sparse.csr_matrix(np.eye(10)[groups])
        x = np.column_stack(
            [np.ones(len(groups)), rng.normal(size=len(groups))]
        )
        y = (
            1.2 * x[:, 1]
            + rng.normal(scale=1.2, size=10)[groups]
            + rng.normal(scale=0.3, size=len(groups))
        )
        fit = REMLDesign(x, (z,)).fit(y)
        self.assertTrue(fit.converged)
        covariance = (
            fit.residual_variance * np.eye(len(groups))
            + fit.component_variances[0] * (z @ z.T).toarray()
        )
        z_inverse_x = np.linalg.solve(covariance, x)
        beta = np.linalg.solve(x.T @ z_inverse_x, z_inverse_x.T @ y)
        np.testing.assert_allclose(fit.coefficients, beta, atol=1e-10)

    def test_sparse_reml_variances_match_dense_reference(self):
        rng = np.random.default_rng(20261218)
        n = 48
        first = np.repeat(np.arange(8), 6)
        second = np.tile(np.arange(12), 4)
        z1 = sparse.csr_matrix(np.eye(8)[first])
        z2 = sparse.csr_matrix(np.eye(12)[second])
        x = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = (
            0.8 * x[:, 1]
            + 0.7 * rng.normal(size=8)[first]
            + 0.4 * rng.normal(size=12)[second]
            + 0.5 * rng.normal(size=n)
        )
        fit = REMLDesign(x, (z1, z2)).fit(y)
        self.assertTrue(fit.converged)

        z = sparse.hstack([z1, z2]).toarray()
        sizes = np.array([8, 12])
        df = n - x.shape[1]

        def dense_objective(theta):
            variance = np.exp(theta[0])
            ratios = np.expm1(theta[1:])
            d = np.repeat(ratios, sizes)
            v0 = np.eye(n) + (z * d) @ z.T
            v0_factor = cho_factor(v0, lower=True)
            logdet = 2.0 * np.log(np.diag(v0_factor[0])).sum()
            vi_x = cho_solve(v0_factor, x)
            vi_y = cho_solve(v0_factor, y)
            fixed_gram = x.T @ vi_x
            fixed_factor = cho_factor(fixed_gram, lower=True)
            logdet_fixed = 2.0 * np.log(np.diag(fixed_factor[0])).sum()
            coefficient = cho_solve(fixed_factor, x.T @ vi_y)
            rss = float(y @ vi_y - (x.T @ vi_y) @ coefficient)
            residual_variance = rss / df
            return 0.5 * (
                df * np.log(residual_variance) + logdet + logdet_fixed
            )

        start = np.array([
            np.log(fit.residual_variance),
            *np.log1p(fit.component_variances / fit.residual_variance),
        ])
        reference = minimize(
            dense_objective,
            start,
            method="L-BFGS-B",
            bounds=[(-8.0, 4.0), (0.0, 8.0), (0.0, 8.0)],
            options={"gtol": 1e-8, "ftol": 1e-10, "maxiter": 400},
        )
        self.assertTrue(reference.success, reference.message)
        residual_variance = np.exp(reference.x[0])
        component_variances = np.expm1(reference.x[1:]) * residual_variance
        self.assertAlmostEqual(fit.objective, reference.fun, places=6)
        np.testing.assert_allclose(
            fit.residual_variance,
            residual_variance,
            rtol=1e-4,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            fit.component_variances,
            component_variances,
            rtol=1e-4,
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
