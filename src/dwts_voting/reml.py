"""Profiled REML for sparse random-intercept designs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class REMLFit:
    """Restricted maximum likelihood estimate for one response vector."""

    coefficients: np.ndarray
    component_variances: np.ndarray
    residual_variance: float
    random_effects: np.ndarray
    objective: float
    converged: bool
    optimizer: str
    at_boundary: bool


class REMLDesign:
    """Reuse the fixed design and sparse Gram matrix across vote paths."""

    def __init__(
        self, fixed: np.ndarray, components: tuple[sparse.spmatrix, ...]
    ) -> None:
        self.fixed = np.asarray(fixed, dtype=float)
        self.sizes = np.array([matrix.shape[1] for matrix in components])
        z = sparse.hstack(components, format="csc")
        self.zt = z.T.tocsr()
        self.gram = (self.zt @ z).tocsc()
        self.identity = sparse.eye(z.shape[1], format="csc")
        self.df = len(fixed) - fixed.shape[1]
        if self.df <= 0 or np.linalg.matrix_rank(self.fixed) != fixed.shape[1]:
            raise ValueError("Fixed effects are not identifiable in this sample")

    def fit(self, response: np.ndarray) -> REMLFit:
        """Use the determinant lemma and Woodbury identity on the sparse system."""

        def profile(
            log_scale: np.ndarray, return_fit: bool = False
        ) -> float | tuple:
            ratios = np.expm1(log_scale)
            sd = np.repeat(np.sqrt(np.maximum(ratios, 0.0)), self.sizes)
            root = sparse.diags(sd, format="csc")
            system = self.identity + root @ self.gram @ root
            factor = splu(
                system, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0
            )
            rhs = sd[:, None] * cross
            solution = factor.solve(rhs)
            adjusted = inner - rhs.T @ solution
            fixed_gram = adjusted[1:, 1:]
            fixed_gram = (fixed_gram + fixed_gram.T) / 2
            chol = cho_factor(fixed_gram, lower=True)
            coefficient = cho_solve(chol, adjusted[1:, 0])
            rss = float(adjusted[0, 0] - adjusted[0, 1:] @ coefficient)
            variance = max(rss / self.df, np.finfo(float).tiny)
            log_determinant = np.log(np.abs(factor.U.diagonal())).sum()
            fixed_determinant = 2 * np.log(np.diag(chol[0])).sum()
            objective = float(
                (self.df * np.log(variance) + log_determinant + fixed_determinant)
                / 2
            )
            if not return_fit:
                return objective
            random_effects = sd * (
                solution[:, 0] - solution[:, 1:] @ coefficient
            )
            return (
                coefficient,
                ratios * variance,
                variance,
                random_effects,
                objective,
            )

        design_and_y = np.column_stack((response, self.fixed))
        cross = self.zt @ design_and_y
        inner = design_and_y.T @ design_and_y
        bounds = [(0.0, 8.0)] * len(self.sizes)
        initial = np.full(len(self.sizes), 0.2)
        result = minimize(
            profile,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-10, "gtol": 1e-5, "maxiter": 120},
        )
        method = "L-BFGS-B"
        if not result.success:
            fallback = minimize(
                profile,
                result.x,
                method="Powell",
                bounds=bounds,
                options={"xtol": 1e-5, "ftol": 1e-9, "maxiter": 120},
            )
            if fallback.success and (
                not np.isfinite(result.fun)
                or fallback.fun <= result.fun + 1e-7
            ):
                result = fallback
                method = "Powell"
        details = profile(result.x, return_fit=True)
        return REMLFit(
            *details,
            bool(result.success and np.isfinite(result.fun)),
            method,
            bool(np.any((result.x <= 1e-6) | (result.x >= 8.0 - 1e-6))),
        )
