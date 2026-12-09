"""Event likelihoods and pre-update predictive diagnostics."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .contexts import EventContext
from .rules import (
    champion_shares,
    combined_scores,
    direct_marginals,
    direct_set_probability,
    finale_order_probability,
    random_event_probability,
    rank_positions,
    save_elimination_probability,
)


def _deterministic_direct_mask(
    context: EventContext, fan_shares: np.ndarray
) -> np.ndarray:
    """Lexicographic tie policy (fan_first / judge_first): 0/1 likelihood."""
    combined = combined_scores(context.judge_share, fan_shares, context.method)
    m, n = combined.shape
    if context.tie_policy == "fan_first":
        secondary = fan_shares  # lower fan share is eliminated first
    elif context.tie_policy == "judge_first":
        secondary = np.broadcast_to(context.judge_share, (m, n))
    else:
        raise ValueError(f"Unknown tie policy: {context.tie_policy}")
    # Worst = lowest combined; ties go to the lower fan/judge share.
    order = np.lexsort((secondary, combined), axis=1)
    return rank_positions(order) < context.k_eliminated


def event_likelihood(
    context: EventContext, fan_shares: np.ndarray, gamma: float = 0.0
) -> np.ndarray:
    """Probability that the rules engine reproduces the observed event."""
    fan_shares = np.atleast_2d(fan_shares)
    m = fan_shares.shape[0]
    if not context.constrained:
        return np.ones(m)
    combined = combined_scores(context.judge_share, fan_shares, context.method)
    if context.kind == "elimination":
        if context.mode == "save":
            return save_elimination_probability(
                combined, context.judge_z, context.eliminated[0], gamma=gamma
            )
        if context.tie_policy == "uniform":
            return direct_set_probability(
                combined, context.eliminated, context.k_eliminated
            )
        mask = _deterministic_direct_mask(context, fan_shares)
        observed = np.zeros(context.n, dtype=bool)
        observed[list(context.eliminated)] = True
        return (mask == observed[None, :]).all(axis=1).astype(float)
    # finales: ordering likelihood (closed tie blocks give 1/prod(m!))
    return finale_order_probability(combined, context.finale_order)


def danger_pair_membership(
    context: EventContext, fan_shares: np.ndarray
) -> np.ndarray:
    """P(i in the danger pair | p) per proposal row, for the observed i."""
    combined = combined_scores(
        context.judge_share, np.atleast_2d(fan_shares), context.method
    )
    return 2.0 * save_elimination_probability(
        combined, context.judge_z, context.eliminated[0], gamma=0.0
    )


def predictive_metrics(
    context: EventContext, proposals: np.ndarray, gamma: float = 0.0
) -> dict:
    """Predictive diagnostics on the fixed pre-update proposal cloud."""
    is_finale = context.kind in ("finale", "finale_staged")
    random_probability = random_event_probability(
        context.n,
        context.k_eliminated,
        context.season,
        is_finale,
        context.n if is_finale else 0,
    )
    out = {
        "pred_probability": np.nan,
        "pred_hit": np.nan,
        "pred_nll": np.nan,
        "danger_coverage": np.nan,
        "winner_hit": np.nan,
        "baseline_judge_probability": np.nan,
        "baseline_judge_hit": np.nan,
        "baseline_random_probability": random_probability,
        "baseline_random_hit": (
            1.0 / context.n if is_finale else random_probability
        ),
    }
    if not context.in_validation:
        return out
    n = context.n
    uniform = np.full((1, n), 1.0 / n)
    if context.kind == "elimination":
        k = context.k_eliminated
        if k == 1:
            combined = combined_scores(
                context.judge_share, proposals, context.method
            )
            combined_u = combined_scores(
                context.judge_share, uniform, context.method
            )
            if context.mode == "save":
                marginals = np.column_stack(
                    [
                        save_elimination_probability(
                            combined, context.judge_z, i, gamma=gamma
                        )
                        for i in range(n)
                    ]
                )
                base = np.array(
                    [
                        save_elimination_probability(
                            combined_u, context.judge_z, i, gamma=gamma
                        )[0]
                        for i in range(n)
                    ]
                )
                coverage = danger_pair_membership(context, proposals).mean()
                out["danger_coverage"] = float(coverage)
            else:
                if context.tie_policy == "uniform":
                    marginals = direct_marginals(combined, 1)
                    base = direct_marginals(combined_u, 1)[0]
                else:
                    marginals = _deterministic_direct_mask(
                        context, proposals
                    ).astype(float)
                    base = _deterministic_direct_mask(
                        context, uniform
                    )[0].astype(float)
            probabilities = marginals.mean(axis=0)
            observed = context.eliminated[0]
            out["pred_probability"] = float(probabilities[observed])
            best = probabilities.max()
            modal = np.flatnonzero(probabilities >= best - 1e-12)
            out["pred_hit"] = (
                float(1.0 / len(modal)) if observed in modal else 0.0
            )
            base_best = base.max()
            base_modal = np.flatnonzero(base >= base_best - 1e-12)
            out["baseline_judge_probability"] = float(base[observed])
            out["baseline_judge_hit"] = (
                float(1.0 / len(base_modal)) if observed in base_modal else 0.0
            )
        else:
            subsets = list(combinations(range(n), k))
            combined = combined_scores(
                context.judge_share, proposals, context.method
            )
            combined_u = combined_scores(
                context.judge_share, uniform, context.method
            )
            set_probs = np.zeros(len(subsets))
            base_probs = np.zeros(len(subsets))
            for s_idx, subset in enumerate(subsets):
                set_probs[s_idx] = direct_set_probability(
                    combined, subset, k
                ).mean()
                base_probs[s_idx] = direct_set_probability(
                    combined_u, subset, k
                )[0]
            observed_set = tuple(sorted(context.eliminated))
            o_idx = subsets.index(observed_set)
            out["pred_probability"] = float(set_probs[o_idx])
            best = set_probs.max()
            modal = np.flatnonzero(set_probs >= best - 1e-12)
            out["pred_hit"] = (
                float(1.0 / len(modal)) if o_idx in modal else 0.0
            )
            out["baseline_judge_probability"] = float(base_probs[o_idx])
            base_best = base_probs.max()
            base_modal = np.flatnonzero(base_probs >= base_best - 1e-12)
            out["baseline_judge_hit"] = (
                float(1.0 / len(base_modal)) if o_idx in base_modal else 0.0
            )
    else:  # finales (verified)
        combined = combined_scores(
            context.judge_share, proposals, context.method
        )
        probability = finale_order_probability(
            combined, context.finale_order
        ).mean()
        out["pred_probability"] = float(probability)
        champions = champion_shares(combined)
        actual = context.finale_order[0]
        best = champions.max()
        modal = np.flatnonzero(champions >= best - 1e-12)
        out["winner_hit"] = (
            float(1.0 / len(modal)) if actual in modal else 0.0
        )
        out["pred_hit"] = out["winner_hit"]
        combined_u = combined_scores(context.judge_share, uniform, context.method)
        base_order = finale_order_probability(
            combined_u, context.finale_order
        )[0]
        out["baseline_judge_probability"] = float(base_order)
        base_champions = champion_shares(combined_u)
        base_best = base_champions.max()
        base_modal = np.flatnonzero(base_champions >= base_best - 1e-12)
        out["baseline_judge_hit"] = (
            float(1.0 / len(base_modal)) if actual in base_modal else 0.0
        )
    probability = out["pred_probability"]
    out["pred_nll"] = (
        -np.log(max(probability, 1e-12))
        if np.isfinite(probability)
        else np.nan
    )
    return out
