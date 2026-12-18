"""Event likelihoods and exact pre-update predictive diagnostics."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import comb

import numpy as np

from .contexts import EventContext
from .rules import (
    TIE_TOL,
    _boundary_blocks,
    champion_shares,
    combined_scores,
    decision_scores,
    direct_marginals,
    direct_set_probability,
    finale_order_probability,
    judge_loser_probability,
    random_event_probability,
    save_elimination_probability,
)


def event_scores(context: EventContext, shares: np.ndarray) -> np.ndarray:
    """Apply the event's method and tie policy to combined scores."""
    base = combined_scores(context.judge_share, shares, context.method)
    return decision_scores(base, context.tie_policy, shares, context.judge_share)


def mixed_event_probability(
    scores: np.ndarray,
    judge_z: np.ndarray,
    order: tuple[int, int, int],
    gamma: float,
) -> np.ndarray:
    """Joint probability of the verified automatic exit, judges' exit and save."""
    auto, judge_out, saved = order
    trio = scores[:, list(order)]
    auto_tie = np.abs(trio - trio.min(axis=1, keepdims=True)) <= TIE_TOL
    auto_probability = auto_tie[:, 0] / auto_tie.sum(axis=1)
    return (
        direct_set_probability(scores, order, 3)
        * auto_probability
        * judge_loser_probability(judge_z[saved], judge_z[judge_out], gamma)
    )


def event_likelihood(
    context: EventContext,
    fan_shares: np.ndarray,
    gamma: float = 0.0,
    scores: np.ndarray | None = None,
) -> np.ndarray:
    """Probability of the history used for conditioning the latent votes."""
    fan_shares = np.atleast_2d(fan_shares)
    if not context.constrained:
        return np.ones(len(fan_shares))
    if scores is None:
        scores = event_scores(context, fan_shares)
    if context.kind != "elimination":
        return finale_order_probability(scores, context.finale_order)
    if context.mode == "save":
        return save_elimination_probability(
            scores, context.judge_z, context.eliminated[0], gamma
        )
    if context.mode == "mixed":
        return mixed_event_probability(
            scores, context.judge_z, context.mixed_order, gamma
        )
    return direct_set_probability(scores, context.eliminated, context.k_eliminated)


def _set_distribution(
    scores: np.ndarray, context: EventContext, gamma: float
) -> dict[tuple[int, ...], float]:
    """Average multi-exit probabilities over unique boundary configurations."""
    n = context.n
    is_mixed = context.mode == "mixed"
    k = 3 if is_mixed else context.k_eliminated
    below, at = _boundary_blocks(scores, k, TIE_TOL)
    if is_mixed:
        minimum = np.abs(scores - scores.min(axis=1, keepdims=True)) <= TIE_TOL
    else:
        minimum = at
    bits = 1 << np.arange(n, dtype=np.int64)
    radix = 1 << n
    encoded = (below @ bits) + (at @ bits) * radix + (minimum @ bits) * radix**2
    patterns, counts = np.unique(encoded, return_counts=True)
    probabilities: dict[tuple[int, ...], float] = defaultdict(float)
    for pattern, count in zip(patterns, counts):
        fixed = tuple(np.flatnonzero((int(pattern) % radix) & bits))
        boundary = tuple(
            np.flatnonzero(((int(pattern) // radix) % radix) & bits)
        )
        minima = set(np.flatnonzero((int(pattern) // radix**2) & bits))
        slots = k - len(fixed)
        probability = count / (len(scores) * comb(len(boundary), slots))
        for tied_choice in combinations(boundary, slots):
            selected = tuple(sorted((*fixed, *tied_choice)))
            if not is_mixed:
                probabilities[selected] += probability
                continue
            possible_auto = minima.intersection(selected)
            for auto in possible_auto:
                first, second = (i for i in selected if i != auto)
                first_out = judge_loser_probability(
                    context.judge_z[second], context.judge_z[first], gamma
                )
                weight = probability / len(possible_auto)
                probabilities[tuple(sorted((auto, first)))] += (
                    weight * float(first_out)
                )
                probabilities[tuple(sorted((auto, second)))] += (
                    weight * float(1.0 - first_out)
                )
    return probabilities


def _modal_hit(probabilities: np.ndarray, observed: int) -> float:
    """Uniform credit across tied modal predictions."""
    modal = probabilities >= probabilities.max() - 1e-12
    return float(modal[observed] / modal.sum())


def _set_hit(probabilities: dict, observed: tuple[int, ...]) -> float:
    """Uniform credit across tied modal elimination sets."""
    best = max(probabilities.values())
    count = sum(value >= best - 1e-12 for value in probabilities.values())
    return float((probabilities.get(observed, 0.0) >= best - 1e-12) / count)


def _single_distribution(
    context: EventContext, scores: np.ndarray, gamma: float
) -> np.ndarray:
    """Marginal exit probabilities for a single elimination event."""
    if context.mode != "save":
        return direct_marginals(scores, 1).mean(axis=0)
    if gamma == 0.0:
        return 0.5 * direct_marginals(scores, 2).mean(axis=0)
    return np.array([
        save_elimination_probability(scores, context.judge_z, i, gamma).mean()
        for i in range(context.n)
    ])


def predictive_metrics(
    context: EventContext,
    proposals: np.ndarray,
    gamma: float = 0.0,
    scores: np.ndarray | None = None,
) -> dict:
    """Evaluate the complete observed elimination set or confirmed finale order."""
    out = dict.fromkeys(
        (
            "pred_probability",
            "pred_hit",
            "pred_nll",
            "danger_coverage",
            "winner_hit",
            "winner_probability",
            "winner_nll",
            "baseline_judge_probability",
            "baseline_judge_hit",
            "baseline_random_probability",
            "baseline_random_hit",
            "baseline_judge_winner_probability",
            "baseline_random_winner_probability",
        ),
        np.nan,
    )
    if not context.in_validation:
        return out
    n = context.n
    finale = context.kind in ("finale", "finale_staged")
    random_probability = random_event_probability(
        n, context.k_eliminated, finale, n if finale else 0
    )
    out["baseline_random_probability"] = float(random_probability)
    out["baseline_random_hit"] = float(1 / n if finale else random_probability)
    if scores is None:
        scores = event_scores(context, proposals)
    uniform = np.full((1, n), 1 / n)
    judge_scores = event_scores(context, uniform)

    if finale:
        observed = context.finale_order[0]
        champions = champion_shares(scores)
        judge_champions = champion_shares(judge_scores)
        out["pred_probability"] = float(
            finale_order_probability(scores, context.finale_order).mean()
        )
        out["baseline_judge_probability"] = float(
            finale_order_probability(judge_scores, context.finale_order)[0]
        )
        out["winner_probability"] = float(champions[observed])
        out["winner_nll"] = float(-np.log(max(champions[observed], 1e-12)))
        out["pred_hit"] = out["winner_hit"] = _modal_hit(champions, observed)
        out["baseline_judge_hit"] = _modal_hit(judge_champions, observed)
        out["baseline_judge_winner_probability"] = float(judge_champions[observed])
        out["baseline_random_winner_probability"] = 1.0 / n
    elif context.k_eliminated == 1:
        observed = context.eliminated[0]
        probabilities = _single_distribution(context, scores, gamma)
        judge_probabilities = _single_distribution(context, judge_scores, gamma)
        out["pred_probability"] = float(probabilities[observed])
        out["pred_hit"] = _modal_hit(probabilities, observed)
        out["baseline_judge_probability"] = float(judge_probabilities[observed])
        out["baseline_judge_hit"] = _modal_hit(judge_probabilities, observed)
        if context.mode == "save":
            out["danger_coverage"] = float(
                direct_marginals(scores, 2)[:, observed].mean()
            )
    else:
        observed_set = tuple(sorted(context.eliminated))
        probabilities = _set_distribution(scores, context, gamma)
        judge_probabilities = _set_distribution(judge_scores, context, gamma)
        out["pred_probability"] = float(probabilities.get(observed_set, 0.0))
        out["pred_hit"] = _set_hit(probabilities, observed_set)
        out["baseline_judge_probability"] = float(
            judge_probabilities.get(observed_set, 0.0)
        )
        out["baseline_judge_hit"] = _set_hit(judge_probabilities, observed_set)
    out["pred_nll"] = float(-np.log(max(out["pred_probability"], 1e-12)))
    return out
