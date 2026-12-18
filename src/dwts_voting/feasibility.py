"""Structural feasibility ranges for vote shares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    OptimizeResult,
    linprog,
    milp,
    minimize,
)
from scipy.stats import rankdata

from .contexts import EventContext, prepare_contexts
from .likelihood import event_likelihood


@dataclass(frozen=True)
class ShareBounds:
    """Lower and upper structural ranges for one event's fan shares."""

    lower: np.ndarray
    upper: np.ndarray
    feasible: bool
    status: str
    rank_best: np.ndarray | None = None
    rank_worst: np.ndarray | None = None


def _lp_constraint_matrices(
    judge_share: np.ndarray, eliminated: tuple[int, ...],
    mixed_order: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode combined-share dominance for direct and mixed eliminations."""
    n = len(judge_share)
    if mixed_order is None:
        pairs = [(e, h) for e in eliminated for h in range(n) if h not in eliminated]
    else:
        automatic, judge_out, saved = mixed_order
        pairs = [(e, h) for e in mixed_order for h in range(n) if h not in mixed_order]
        pairs.extend([(automatic, judge_out), (automatic, saved)])
    rows, rhs = [], []
    for worse, better in pairs:
        row = np.zeros(n)
        row[worse] = 1.0
        row[better] = -1.0
        rows.append(row)
        rhs.append(judge_share[better] - judge_share[worse])
    return np.asarray(rows).reshape(-1, n), np.asarray(rhs)


def _solve_lp(
    objective: np.ndarray,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
) -> OptimizeResult:
    """Solve one bounded LP with the shared HiGHS settings."""
    return linprog(
        objective,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0, 1),
        method="highs",
    )


def percentage_share_bounds(
    judge_share: np.ndarray, eliminated: tuple[int, ...],
    mixed_order: tuple[int, int, int] | None = None,
) -> ShareBounds:
    """Per-contestant LP bounds for percentage events."""
    judge_share = np.asarray(judge_share, dtype=float)
    n = len(judge_share)
    a_ub, b_ub = _lp_constraint_matrices(judge_share, eliminated, mixed_order)
    a_eq = np.ones((1, n))
    b_eq = np.ones(1)
    probe = _solve_lp(np.zeros(n), a_ub, b_ub, a_eq, b_eq)
    if not probe.success:
        return ShareBounds(
            np.full(n, np.nan), np.full(n, np.nan), False, str(probe.message)
        )
    lower = np.empty(n)
    upper = np.empty(n)
    for i in range(n):
        objective = np.zeros(n)
        objective[i] = 1.0
        result_min = _solve_lp(objective, a_ub, b_ub, a_eq, b_eq)
        result_max = _solve_lp(-objective, a_ub, b_ub, a_eq, b_eq)
        if not (result_min.success and result_max.success):
            return ShareBounds(
                np.full(n, np.nan),
                np.full(n, np.nan),
                False,
                f"bound solve failed for contestant {i}",
            )
        lower[i] = result_min.fun
        upper[i] = -result_max.fun
    return ShareBounds(lower, upper, True, "optimal")


def max_entropy_point(
    judge_share: np.ndarray, eliminated: tuple[int, ...],
    mixed_order: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """The unique static maximum-entropy feasible point."""
    judge_share = np.asarray(judge_share, dtype=float)
    n = len(judge_share)
    a_ub, b_ub = _lp_constraint_matrices(judge_share, eliminated, mixed_order)

    def objective(p: np.ndarray) -> float:
        p = np.maximum(p, 1e-15)
        return float(np.sum(p * np.log(n * p)))

    def gradient(p: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(p, 1e-15) * n) + 1.0

    constraints = [
        {"type": "eq", "fun": lambda p: p.sum() - 1.0, "jac": lambda p: np.ones(n)},
        {
            "type": "ineq",
            "fun": lambda p: b_ub - a_ub @ p,
            "jac": lambda p: -a_ub,
        },
    ]
    start = np.full(n, 1.0 / n)
    # Nudge the start into the interior of the elimination constraints.
    result = minimize(
        objective,
        start,
        jac=gradient,
        bounds=[(1e-12, 1.0)] * n,
        constraints=constraints,
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        return np.full(n, np.nan)
    point = np.maximum(result.x, 0.0)
    return point / point.sum()


def _rank_milp_bounds(
    judge_rank: np.ndarray,
    constraints: list[tuple[int, int]],
    scale: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Min/max fan rank per contestant subject to pairwise dominance."""
    n = len(judge_rank)
    size = n * n  # x[i, r] with r = 0..n-1 (rank r+1)
    # Assignment equalities.
    a_eq = np.zeros((2 * n, size))
    for i in range(n):
        a_eq[i, i * n : (i + 1) * n] = 1.0
        for r in range(n):
            a_eq[n + r, i * n + r] = 1.0
    b_eq = np.ones(2 * n)
    # Dominance inequalities: -(scale)(rF_worse - rF_better) <= -RHS.
    # C-dominance: 2 rJ_w + 2 rF_w >= 2 rJ_b + 2 rF_b
    #   -> 2 (rF_w - rF_b) >= 2 (rJ_b - rJ_w)                (scale = 2)
    # C^F-dominance multiplies judge ranks by (n + 1):
    #   -> (2n + 3) (rF_w - rF_b) >= 2 (n + 1) (rJ_b - rJ_w) (scale = 2n + 3)
    judge_weight = 2.0 if scale == 2 else 2.0 * (n + 1)
    a_ub_rows, b_ub_vals = [], []
    for worse, better in constraints:
        row = np.zeros(size)
        for r in range(n):
            row[worse * n + r] = -scale * (r + 1)
            row[better * n + r] = scale * (r + 1)
        a_ub_rows.append(row)
        b_ub_vals.append(-judge_weight * (judge_rank[better] - judge_rank[worse]))
    linear_constraints = [LinearConstraint(a_eq, b_eq, b_eq)]
    if a_ub_rows:
        a_ub = np.asarray(a_ub_rows)
        b_ub = np.asarray(b_ub_vals)
        linear_constraints.append(LinearConstraint(a_ub, -np.inf, b_ub))
    integrality = np.ones(size)
    bounds = Bounds(0, 1)
    lower = np.empty(n)
    upper = np.empty(n)
    for i in range(n):
        objective = np.zeros(size)
        for r in range(n):
            objective[i * n + r] = r + 1
        res_min = milp(
            objective,
            constraints=linear_constraints,
            integrality=integrality,
            bounds=bounds,
        )
        res_max = milp(
            -objective,
            constraints=linear_constraints,
            integrality=integrality,
            bounds=bounds,
        )
        if not (res_min.success and res_max.success):
            return None
        lower[i] = res_min.fun
        upper[i] = -res_max.fun
    return lower, upper


def rank_share_bounds(
    judge_share: np.ndarray,
    eliminated: tuple[int, ...],
    mode: str = "direct",
    tie_policy: str = "uniform",
    mixed_order: tuple[int, int, int] | None = None,
) -> ShareBounds:
    """Share limits from compatible fan orderings."""
    judge_share = np.asarray(judge_share, dtype=float)
    n = len(judge_share)
    judge_rank = rankdata(-judge_share, method="average")
    survivors = [h for h in range(n) if h not in eliminated]
    scale = 2 * n + 3 if tie_policy == "fan_first" else 2
    if mode in ("direct", "mixed"):
        if mode == "mixed":
            auto, judge_out, saved = mixed_order
            trio = set(mixed_order)
            constraints = [(i, j) for i in trio for j in range(n) if j not in trio]
            constraints.extend(((auto, judge_out), (auto, saved)))
        else:
            constraints = [(e, h) for e in eliminated for h in survivors]
        solved = _rank_milp_bounds(judge_rank, constraints, scale)
        if solved is None:
            return ShareBounds(
                np.full(n, np.nan), np.full(n, np.nan), False, "milp failed"
            )
        rank_min, rank_max = solved
    elif mode == "save":
        target = eliminated[0]
        rank_min = np.full(n, np.inf)
        rank_max = np.full(n, -np.inf)
        any_feasible = False
        for partner in range(n):
            if partner == target:
                continue
            pair = {target, partner}
            constraints = [
                (member, other)
                for member in pair
                for other in range(n)
                if other not in pair
            ]
            solved = _rank_milp_bounds(judge_rank, constraints, scale)
            if solved is None:
                continue
            any_feasible = True
            rank_min = np.minimum(rank_min, solved[0])
            rank_max = np.maximum(rank_max, solved[1])
        if not any_feasible:
            return ShareBounds(
                np.full(n, np.nan),
                np.full(n, np.nan),
                False,
                "no feasible danger pair",
            )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    upper = 1.0 / rank_min
    lower = np.where(rank_max <= 1 + 1e-9, 1.0 / n, 0.0)
    return ShareBounds(lower, upper, True, "optimal", rank_min, rank_max)


def static_rank_baseline(
    context: EventContext, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Symmetric Dirichlet(1) conditioned on the observed event (rank static)."""
    share_sum = np.zeros(context.n)
    weight_sum = 0.0
    accepted = 0
    total = 0
    for _ in range(8):
        cloud = rng.dirichlet(np.ones(context.n), size=draws)
        likelihood = event_likelihood(context, cloud)
        accepted += int((likelihood > 0).sum())
        share_sum += likelihood @ cloud
        weight_sum += likelihood.sum()
        total += draws
        if accepted >= draws // 2:
            break
    if not accepted:
        return np.full(context.n, np.nan), 0.0
    return share_sum / weight_sum, accepted / total


def feasibility_table(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    static_draws: int = 20000,
    seed: int = 202611,
) -> pd.DataFrame:
    """Compute structural bounds and static baselines for every validated event."""
    rng = np.random.default_rng(seed)
    contexts = prepare_contexts(panel, events)
    rows = []
    for context in contexts:
        if not context.in_validation:
            continue
        if context.method == "percentage" and context.mode != "ordering":
            mixed_order = context.mixed_order if context.mode == "mixed" else None
            bounds = percentage_share_bounds(
                context.judge_share, context.eliminated, mixed_order
            )
            static_point = (
                max_entropy_point(context.judge_share, context.eliminated, mixed_order)
                if bounds.feasible
                else np.full(context.n, np.nan)
            )
            static_acceptance = np.nan
            rank_min = rank_max = np.full(context.n, np.nan)
        elif context.method == "rank" and context.mode in ("direct", "save", "mixed"):
            bounds = rank_share_bounds(
                context.judge_share,
                context.eliminated,
                mode=context.mode,
                tie_policy=context.tie_policy,
                mixed_order=context.mixed_order,
            )
            static_point, static_acceptance = static_rank_baseline(
                context, static_draws, rng
            )
            if bounds.rank_best is not None:
                rank_min, rank_max = bounds.rank_best, bounds.rank_worst
            else:
                rank_min = rank_max = np.full(context.n, np.nan)
        else:  # finales: ordering events carry no elimination bounds
            continue
        for i, contestant_id in enumerate(context.contestant_ids):
            rows.append(
                {
                    "event_id": context.event_id,
                    "season": context.season,
                    "week": context.week,
                    "contestant_id": contestant_id,
                    "celebrity_name": context.names[i],
                    "method": context.method,
                    "mode": context.mode,
                    "tie_policy": context.tie_policy,
                    "feasible": bounds.feasible,
                    "solver_status": bounds.status,
                    "share_lower": bounds.lower[i],
                    "share_upper": bounds.upper[i],
                    "share_lower_approached_in_limit": bool(
                        bounds.feasible
                        and context.method == "rank"
                        and bounds.lower[i] == 0.0
                    ),
                    "fan_rank_best": (
                        rank_min[i] if context.method == "rank" else np.nan
                    ),
                    "fan_rank_worst": (
                        rank_max[i] if context.method == "rank" else np.nan
                    ),
                    "static_baseline_share": static_point[i],
                    "static_baseline_acceptance": static_acceptance,
                    "eliminated": i in context.eliminated,
                }
            )
    return pd.DataFrame(rows)
