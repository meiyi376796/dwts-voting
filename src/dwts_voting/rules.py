"""Voting rules: deterministic helpers and a probabilistic event engine.

Higher scores and shares are better. Deterministic helpers use explicit tie
conventions; probabilistic analyses use uniform boundary ties and a two-stage
danger-pair model for the judges' save.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, factorial
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, gammaln
from scipy.stats import rankdata

Method = Literal["percentage", "rank"]
TieMethod = Literal["average", "min", "dense", "ordinal"]
TiePolicy = Literal["uniform", "fan_first", "judge_first"]
TIE_TOL = 1e-9


def rule_for_season(season: int) -> str:
    """Historical combination method: seasons 3-27 use percentages; others ranks."""
    return "percentage" if 3 <= int(season) <= 27 else "rank"


@dataclass(frozen=True)
class SeasonPolicy:
    """Elimination policy for one season."""

    method: Method
    mode: Literal["direct", "save"]
    tie_policy: TiePolicy
    mode_verified: bool


def season_policy(season: int) -> SeasonPolicy:
    """Historical elimination policy, with the season-28 breakpoint assumption."""
    season = int(season)
    if season <= 2:
        return SeasonPolicy("rank", "direct", "uniform", True)
    if season <= 27:
        return SeasonPolicy("percentage", "direct", "uniform", True)
    if season <= 31:
        return SeasonPolicy("rank", "save", "uniform", True)
    if season == 32:
        return SeasonPolicy("rank", "direct", "uniform", True)
    if season == 33:
        return SeasonPolicy("rank", "direct", "uniform", False)
    return SeasonPolicy("rank", "direct", "fan_first", True)


@dataclass(frozen=True)
class RuleResult:
    """Normalised inputs, ranks and combined ordering under one rule."""

    method: Method
    judge_share: np.ndarray
    fan_share: np.ndarray
    judge_rank: np.ndarray
    fan_rank: np.ndarray
    combined: np.ndarray
    order: np.ndarray


@dataclass(frozen=True)
class EliminationResult:
    """Danger set and eliminated contestants under a deterministic rule."""

    rule: RuleResult
    danger: tuple[int, ...]
    eliminated: tuple[int, ...]
    judges_choice: bool


def _vector(values: ArrayLike, name: str) -> np.ndarray:
    """Validate a non-negative one-dimensional vector with a positive sum."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < 2:
        raise ValueError(
            f"{name} must be a one-dimensional vector with at least two entries"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    if (array < 0).any():
        raise ValueError(f"{name} cannot contain negative values")
    if array.sum() <= 0:
        raise ValueError(f"{name} must have a positive sum")
    return array


def _validate(
    judge_scores: ArrayLike, fan_votes: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Validate that judge and fan vectors are non-empty and aligned."""
    judges = _vector(judge_scores, "judge_scores")
    fans = _vector(fan_votes, "fan_votes")
    if len(judges) != len(fans):
        raise ValueError("judge_scores and fan_votes must have the same length")
    return judges, fans


def _ranks_descending(values: np.ndarray, method: TieMethod) -> np.ndarray:
    """Ranks with the largest value best, using the given tie method."""
    return rankdata(-values, method=method)


def combine_percentage(
    judge_scores: ArrayLike, fan_votes: ArrayLike, judge_weight: float = 0.5
) -> RuleResult:
    """Combine normalised shares; larger combined values are better."""
    if not 0 <= judge_weight <= 1:
        raise ValueError("judge_weight must lie in [0, 1]")
    judges, fans = _validate(judge_scores, fan_votes)
    judge_share = judges / judges.sum()
    fan_share = fans / fans.sum()
    combined = judge_weight * judge_share + (1 - judge_weight) * fan_share
    judge_rank = _ranks_descending(judges, "average")
    fan_rank = _ranks_descending(fans, "average")
    order = np.argsort(-combined, kind="stable")
    return RuleResult(
        "percentage", judge_share, fan_share, judge_rank, fan_rank, combined, order
    )


def combine_rank(
    judge_scores: ArrayLike, fan_votes: ArrayLike, tie_method: TieMethod = "average"
) -> RuleResult:
    """Combine rank positions; smaller rank sums are better."""
    judges, fans = _validate(judge_scores, fan_votes)
    judge_share = judges / judges.sum()
    fan_share = fans / fans.sum()
    judge_rank = _ranks_descending(judges, tie_method)
    fan_rank = _ranks_descending(fans, tie_method)
    combined = judge_rank + fan_rank
    # Tied rank sums are broken by higher fan support.
    order = np.lexsort((-fan_share, combined))
    return RuleResult(
        "rank", judge_share, fan_share, judge_rank, fan_rank, combined, order
    )


def resolve_elimination(
    judge_scores: ArrayLike,
    fan_votes: ArrayLike,
    method: Method = "percentage",
    n_eliminated: int = 1,
    judges_choice: bool = False,
    judge_weight: float = 0.5,
    tie_method: TieMethod = "average",
) -> EliminationResult:
    """Deterministic direct elimination or judges' choice from the bottom k+1."""
    if method == "percentage":
        result = combine_percentage(judge_scores, fan_votes, judge_weight=judge_weight)
    elif method == "rank":
        result = combine_rank(judge_scores, fan_votes, tie_method=tie_method)
    else:
        raise ValueError(f"Unknown method: {method}")
    judges = np.asarray(judge_scores, dtype=float)
    n = len(judges)
    if not 1 <= n_eliminated < n:
        raise ValueError("n_eliminated must be between 1 and n-1")
    danger_size = n_eliminated + int(judges_choice)
    danger = tuple(int(i) for i in result.order[-danger_size:][::-1])  # worst first
    if not judges_choice:
        return EliminationResult(result, danger, danger, False)
    worse_combined_first = result.order[::-1]
    combined_priority = np.empty(n, dtype=int)
    combined_priority[worse_combined_first] = np.arange(n)
    chosen = sorted(danger, key=lambda i: (judges[i], combined_priority[i], i))[
        :n_eliminated
    ]
    return EliminationResult(result, danger, tuple(int(i) for i in chosen), True)


def rank_positions(order: np.ndarray) -> np.ndarray:
    """Position of each column within each row's ordering."""
    m, n = order.shape
    positions = np.empty((m, n), dtype=np.int64)
    np.put_along_axis(
        positions,
        order,
        np.broadcast_to(np.arange(n, dtype=np.int64), (m, n)),
        axis=1,
    )
    return positions


def fan_ranks(probabilities: np.ndarray) -> np.ndarray:
    """Descending ranks, averaging exact ties without sorting tied IDs."""
    probabilities = np.atleast_2d(probabilities)
    order = np.argsort(-probabilities, axis=1)
    sorted_shares = np.take_along_axis(probabilities, order, axis=1)
    tied = (sorted_shares[:, 1:] == sorted_shares[:, :-1]).any(axis=1)
    ranks = (rank_positions(order) + 1).astype(float)
    if tied.any():
        ranks[tied] = rankdata(-probabilities[tied], method="average", axis=1)
    return ranks


def combined_scores(
    judge_share: np.ndarray, fan_shares: np.ndarray, method: Method
) -> np.ndarray:
    """Combined scores, larger is better, one row per scenario."""
    fan_shares = np.atleast_2d(np.asarray(fan_shares, dtype=float))
    judge_share = np.asarray(judge_share, dtype=float)
    if judge_share.ndim == 1:
        judge_share = judge_share[None, :]
    if judge_share.shape[1] != fan_shares.shape[1] or judge_share.shape[0] not in (
        1,
        fan_shares.shape[0],
    ):
        raise ValueError("fan_shares and judge_share must cover the same lineup")
    if method == "percentage":
        return 0.5 * judge_share + 0.5 * fan_shares
    if method == "rank":
        judge_rank = rankdata(-judge_share, method="average", axis=1)
        return -(judge_rank + fan_ranks(fan_shares))
    raise ValueError(f"Unknown method: {method}")


def judge_zscore(judge_values: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Within-lineup standardised judge input; all-tied lineups give 0."""
    values = np.asarray(judge_values, dtype=float)
    if axis is None:
        sd = values.std()
        if sd <= 1e-12:
            return np.zeros_like(values)
        return (values - values.mean()) / sd
    mean = values.mean(axis=axis, keepdims=True)
    sd = values.std(axis=axis, keepdims=True)
    z = (values - mean) / np.where(sd > 1e-12, sd, 1.0)
    return np.where(sd > 1e-12, z, 0.0)


def _boundary_blocks(
    combined: np.ndarray, k: int, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Split each row at the k-th worst combined score: (below, at) masks."""
    combined = np.atleast_2d(combined)
    n = combined.shape[1]
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n")
    boundary = np.partition(combined, k - 1, axis=1)[:, k - 1]
    below = combined < (boundary - tol)[:, None]
    at = np.abs(combined - boundary[:, None]) <= tol
    return below, at


def decision_scores(
    combined: np.ndarray,
    tie_policy: TiePolicy,
    fan_shares: np.ndarray,
    judge_share: np.ndarray,
    tol: float = TIE_TOL,
) -> np.ndarray:
    """Apply a secondary ranking. Residual ties retain exactly equal keys."""
    combined = np.atleast_2d(combined)
    if tie_policy == "uniform":
        return combined
    if tie_policy == "fan_first":
        secondary = fan_shares
    elif tie_policy == "judge_first":
        secondary = judge_share
    else:
        raise ValueError(f"Unknown tie policy: {tie_policy}")
    order = np.argsort(combined, axis=1)
    ordered = np.take_along_axis(combined, order, axis=1)
    cuts = np.diff(ordered, axis=1) > tol
    groups = np.column_stack((np.zeros(len(combined), dtype=int), cuts.cumsum(axis=1)))
    primary = np.take_along_axis(groups, rank_positions(order), axis=1)
    return (combined.shape[1] + 1) * primary - fan_ranks(secondary)


def judge_loser_probability(
    z_survivor: np.ndarray, z_loser: np.ndarray, gamma: float
) -> np.ndarray:
    """Save probability for the higher-scored couple, including limiting rule."""
    difference = np.asarray(z_survivor) - np.asarray(z_loser)
    if np.isposinf(gamma):
        return np.where(
            difference > 1e-12, 1.0, np.where(difference < -1e-12, 0.0, 0.5)
        )
    return expit(gamma * difference)


def direct_set_probability(
    combined: np.ndarray, eliminated: tuple[int, ...], k: int, tol: float = TIE_TOL
) -> np.ndarray:
    """Probability of the observed eliminated set per scenario."""
    combined = np.atleast_2d(np.asarray(combined, dtype=float))
    m, n = combined.shape
    eliminated = tuple(int(i) for i in eliminated)
    if len(eliminated) != k or len(set(eliminated)) != k:
        raise ValueError("eliminated must list exactly k distinct indices")
    if any(i < 0 or i >= n for i in eliminated):
        raise ValueError("eliminated index out of range")
    below, at = _boundary_blocks(combined, k, tol)
    size_below = below.sum(axis=1)
    size_at = at.sum(axis=1)
    need = k - size_below
    mask = np.zeros((m, n), dtype=bool)
    mask[:, list(eliminated)] = True
    valid = (below & ~mask).sum(axis=1) == 0  # L subset of H
    valid &= (mask & ~(below | at)).sum(axis=1) == 0  # H subset of L or B
    feasible = valid & (need >= 0) & (need <= size_at)
    need_safe = np.clip(need, 0, None)
    log_count = (
        gammaln(size_at + 1)
        - gammaln(need_safe + 1)
        - gammaln(np.clip(size_at - need_safe, 0, None) + 1)
    )
    return np.where(feasible, np.exp(-log_count), 0.0)


def direct_marginals(combined: np.ndarray, k: int, tol: float = TIE_TOL) -> np.ndarray:
    """Per-scenario marginal elimination probability under the uniform policy."""
    combined = np.atleast_2d(np.asarray(combined, dtype=float))
    below, at = _boundary_blocks(combined, k, tol)
    size_below = below.sum(axis=1, keepdims=True)
    size_at = at.sum(axis=1, keepdims=True)
    need = np.clip(k - size_below, 0, None)
    share = np.divide(
        need, size_at, out=np.zeros_like(size_at, dtype=float), where=size_at > 0
    )
    return np.where(below, 1.0, np.where(at, share, 0.0))


def _loser_probs(judge_z: np.ndarray, gamma: float) -> np.ndarray:
    """loser[a, b] = P(b eliminated | danger pair {a, b}) = sigma(gamma (T_a - T_b))."""
    z = np.asarray(judge_z, dtype=float)
    return judge_loser_probability(z[None, :, None], z[None, None, :], gamma)


def save_elimination_probability(
    combined: np.ndarray,
    judge_z: np.ndarray,
    eliminated: int,
    gamma: float = 0.0,
    tol: float = TIE_TOL,
) -> np.ndarray:
    """Probability that ``eliminated`` leaves in a save event."""
    combined = np.atleast_2d(np.asarray(combined, dtype=float))
    m, n = combined.shape
    i = int(eliminated)
    if not 0 <= i < n:
        raise ValueError("eliminated index out of range")
    below, at = _boundary_blocks(combined, 2, tol)
    size_below = below.sum(axis=1)
    size_at = at.sum(axis=1)
    in_below = below[:, i]
    in_at = at[:, i]
    probability = np.zeros(m)
    if abs(gamma) <= 1e-12:
        # Even chance within the pair: P = 0.5 * P(i in the danger pair).
        pair_membership = np.where(
            in_below,
            1.0,
            np.where(
                in_at,
                np.divide(
                    2.0 - size_below,
                    size_at,
                    out=np.zeros(m),
                    where=size_at > 0,
                ),
                0.0,
            ),
        )
        return 0.5 * pair_membership
    lose = _loser_probs(judge_z, gamma)[0]  # lose[a, b] = P(b out | {a, b})
    # Case 1: unique worst l exists; pair = {l, b}, b uniform over the block.
    unique = size_below == 1
    if unique.any():
        rows = np.flatnonzero(unique)
        l_index = np.argmax(below[unique], axis=1)
        block = at[unique]
        block_size = size_at[unique].astype(float)
        sel = in_below[unique]
        if sel.any():
            # i is the unique worst: P = mean over partners b of P(i out | {l=i, b}).
            # i is not in the boundary block, so the j = i term contributes zero.
            prob_i = (lose[None, :, i] * block).sum(axis=1) / block_size
            probability[rows[sel]] = prob_i[sel]
        sel = in_at[unique] & ~in_below[unique]
        if sel.any():
            probability[rows[sel]] = lose[l_index[sel], i] / block_size[sel]
    # Case 2: minimum tied (no unique worst); all pairs uniform within the block.
    tied = (size_below == 0) & in_at
    if tied.any():
        rows = np.flatnonzero(tied)
        block = at[rows]
        size = size_at[rows].astype(float)
        total = size * (size - 1) / 2.0
        summed = (lose[None, :, i] * block).sum(axis=1) - 0.5  # drop j = i term
        probability[rows] = np.maximum(summed / total, 0.0)
    return probability


def finale_order_probability(
    combined: np.ndarray, order: tuple[int, ...], tol: float = TIE_TOL
) -> np.ndarray:
    """Probability that uniform tie-breaking reproduces the observed ordering."""
    combined = np.atleast_2d(np.asarray(combined, dtype=float))
    m_rows, n = combined.shape
    idx = [int(i) for i in order]
    if sorted(idx) != list(range(n)):
        raise ValueError("order must be a permutation of all candidate indices")
    block = combined[:, idx]  # column a = a-th best under the observed order
    better = block[:, :-1]
    worse = block[:, 1:]
    valid = ~((better < worse - tol).any(axis=1))
    tied = np.abs(better - worse) <= tol  # (M, n-1) tie between positions a, a+1
    boundary = np.concatenate([np.ones((m_rows, 1), bool), ~tied], axis=1)
    block_id = np.cumsum(boundary, axis=1) - 1  # (M, n)
    sizes = (block_id[:, None, :] == np.arange(n)[None, :, None]).sum(axis=2)
    log_penalty = gammaln(sizes + 1).sum(axis=1)
    return np.where(valid, np.exp(-log_penalty), 0.0)


def champion_shares(combined: np.ndarray) -> np.ndarray:
    """Fractional per-candidate win frequencies under uniform tie-breaking."""
    combined = np.atleast_2d(np.asarray(combined, dtype=float))
    best = combined.max(axis=1, keepdims=True)
    tied = np.abs(combined - best) <= TIE_TOL
    return (tied / tied.sum(axis=1, keepdims=True)).mean(axis=0)


def sample_direct(
    combined: np.ndarray,
    k: int,
    tie_policy: TiePolicy,
    fan_shares: np.ndarray,
    judge_share: np.ndarray,
    u_tie: np.ndarray,
    tol: float = TIE_TOL,
) -> np.ndarray:
    """Sample eliminated sets row-wise with shared uniforms."""
    combined = np.atleast_2d(np.asarray(combined, dtype=float))
    scores = decision_scores(combined, tie_policy, fan_shares, judge_share, tol)
    below, at = _boundary_blocks(scores, k, tol)
    size_below = below.sum(axis=1)
    need = k - size_below
    key = np.where(at, u_tie, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    picked = at & (rank_positions(order) < need[:, None])
    return below | picked


def sample_save(
    combined: np.ndarray,
    judge_z: np.ndarray,
    gamma: float,
    u_tie: np.ndarray,
    u_choice: np.ndarray,
    tol: float = TIE_TOL,
) -> np.ndarray:
    """Sample the saved-event eliminated index with shared uniforms."""
    combined = np.atleast_2d(np.asarray(combined, dtype=float))
    m, n = combined.shape
    below, at = _boundary_blocks(combined, 2, tol)
    size_below = below.sum(axis=1)
    key = np.where(at, u_tie, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    slots = (2 - size_below)[:, None]
    in_pair = below | (at & (rank_positions(order) < slots))
    z = np.asarray(judge_z, dtype=float)
    first = np.argmax(in_pair, axis=1)
    second = n - 1 - np.argmax(in_pair[:, ::-1], axis=1)
    if z.ndim == 2:  # per-row judge standings (e.g. perturbed judge channel)
        z_first = z[np.arange(m), first]
        z_second = z[np.arange(m), second]
    else:
        z_first = z[first]
        z_second = z[second]
    p_first_out = judge_loser_probability(z_second, z_first, gamma)
    first_loses = u_choice < p_first_out
    return np.where(first_loses, first, second)


def random_event_probability(
    n: int, n_eliminated: int, finale: bool, n_finalists: int
) -> float:
    """Uniform-baseline probability of the observed event."""
    if finale and n_finalists >= 2:
        return 1.0 / factorial(n_finalists)
    if not n_eliminated:
        return np.nan
    return 1.0 / comb(n, n_eliminated)
