"""Sequential particle filter for fan vote shares."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contexts import EventContext, WeekSamples, prepare_contexts
from .likelihood import event_likelihood, predictive_metrics

EPS = 1e-10


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantiles: tuple[float, ...]
) -> np.ndarray:
    """Weighted quantiles column-wise; values (M, n), weights (M,)."""
    positive = weights > 0
    values, weights = values[positive], weights[positive]
    order = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    sorted_weights = np.take_along_axis(
        np.broadcast_to(weights[:, None], values.shape), order, axis=0
    )
    cumulative = np.cumsum(sorted_weights, axis=0)
    cumulative /= cumulative[-1:, :]
    out = np.empty((len(quantiles), values.shape[1]))
    for j in range(values.shape[1]):
        out[:, j] = np.interp(quantiles, cumulative[:, j], sorted_values[:, j])
    return out


def map_parent(
    parent_ids: list[str], parent: np.ndarray, ids: list[str], default: float
) -> np.ndarray:
    """Map parent particle rows onto the current lineup by contestant id."""
    positions = {cid: idx for idx, cid in enumerate(parent_ids)}
    out = np.full((parent.shape[0], len(ids)), default)
    for j, cid in enumerate(ids):
        if cid in positions:
            out[:, j] = parent[:, positions[cid]]
    return out


def centred_log(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Log shares with their row mean removed."""
    logged = np.log(np.maximum(values, EPS))
    return logged - logged.mean(axis=axis, keepdims=True)


def infer(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    beta: float,
    rho: float,
    kappa: float,
    draws: int,
    seed: int,
    gamma: float = 0.0,
    keep_prior: int = 2000,
    keep_posterior: int = 2000,
    keep_samples: bool = True,
    particle_state_size: int = 5000,
    ess_fraction: float = 0.1,
    max_extra_batches: int = 20,
    seasons: tuple[int, int] | None = None,
    verbose: bool = False,
    contexts: list[EventContext] | None = None,
    keep_estimates: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[int, int], WeekSamples]]:
    """Run the sequential filter over all settlement events."""
    if beta < 0 or rho < 0 or kappa <= 0 or draws < 100:
        raise ValueError("beta/rho must be >= 0, kappa > 0 and draws >= 100")
    if not 0 < ess_fraction <= 1 or max_extra_batches < 0:
        raise ValueError(
            "ess_fraction must lie in (0, 1] and max_extra_batches must be >= 0"
        )
    if contexts is None:
        contexts = prepare_contexts(panel, events)
    if seasons is not None:
        low, high = seasons
        contexts = [c for c in contexts if low <= c.season <= high]
    previous: dict[int, tuple[list[str], np.ndarray]] = {}
    estimate_rows, weekly_rows = [], []
    samples: dict[tuple[int, int], WeekSamples] = {}
    for context in contexts:
        seeds = np.random.SeedSequence([seed, context.season, context.week])
        transition_seed, export_prior_seed, export_posterior_seed = seeds.spawn(3)
        rng = np.random.default_rng(transition_seed)
        n = context.n
        ids = context.contestant_ids
        log_judge = centred_log(context.judge_share)
        if context.season in previous:
            parent_ids, parent_cloud = previous[context.season]
            parent = map_parent(parent_ids, parent_cloud, ids, 1.0 / n)
        else:
            parent = np.full((particle_state_size, n), 1.0 / n)

        def propose(size: int) -> np.ndarray:
            if len(parent) >= size:
                take = rng.choice(len(parent), size=size, replace=False)
                chosen = parent[take]
            else:
                take = rng.integers(0, len(parent), size=size)
                chosen = parent[take]
            logits = beta * log_judge[None, :] + rho * centred_log(chosen)
            logits = logits - logits.max(axis=1, keepdims=True)
            centre = np.exp(logits)
            centre /= centre.sum(axis=1, keepdims=True)
            gamma_draws = rng.gamma(shape=kappa * centre, scale=1.0)
            return gamma_draws / gamma_draws.sum(axis=1, keepdims=True)

        proposals = propose(draws)
        pre_update = proposals
        if keep_samples:
            prior_rng = np.random.default_rng(export_prior_seed)
            prior_take = prior_rng.choice(
                draws, size=min(keep_prior, draws), replace=False
            )
            retained_prior = pre_update[prior_take]
        predictive = predictive_metrics(context, proposals, gamma=gamma)
        likelihood = event_likelihood(context, proposals, gamma=gamma)
        extra_batches = 0
        ess_minimum = ess_fraction * draws
        while context.constrained and extra_batches < max_extra_batches:
            weight_sum = likelihood.sum()
            if weight_sum > 0:
                current_ess = (weight_sum**2) / (likelihood**2).sum()
                if current_ess >= ess_minimum:
                    break
            # Also retry when the first cloud has no compatible draw. Extra
            # batches come from the same pre-update proposal distribution.
            extra = propose(draws)
            proposals = np.vstack([proposals, extra])
            likelihood = np.concatenate(
                [likelihood, event_likelihood(context, extra, gamma=gamma)]
            )
            extra_batches += 1
        weight_sum = likelihood.sum()
        fallback = context.constrained and weight_sum <= 0
        if weight_sum > 0:
            weights = likelihood / weight_sum
        else:
            weights = np.full(len(likelihood), 1.0 / len(likelihood))
        ess = float(1.0 / np.sum(weights**2)) if weight_sum > 0 else 0.0
        ess_target_met = bool(weight_sum > 0 and ess >= ess_minimum)
        status = "prior_fallback_no_compatible_draw" if fallback else "conditioned"
        if context.constrained and not fallback and not ess_target_met:
            status = "conditioned_low_ess"
        if not context.constrained:
            status = "unconstrained" if context.kind == "none" else "descriptive_only"
        mean = weights @ proposals
        positive = np.flatnonzero(likelihood > 0)
        if len(positive):
            closest = positive[
                np.argmin(((proposals[positive] - mean[None, :]) ** 2).sum(axis=1))
            ]
            representative = proposals[closest]
        else:
            representative = mean.copy()
        back_check = np.nan
        if context.in_validation:
            back_check = float(
                event_likelihood(
                    context, representative[None, :], gamma=gamma
                )[0]
                > 0
            )
        weekly_rows.append(
            {
                "season": context.season,
                "week": context.week,
                "event_id": context.event_id,
                "kind": context.kind,
                "method": context.method,
                "mode": context.mode,
                "tie_policy": context.tie_policy,
                "n_active": n,
                "k_eliminated": context.k_eliminated,
                "score_weeks": context.score_weeks,
                "vote_weeks": context.vote_weeks,
                "vote_scope": context.vote_scope,
                "evidence_status": context.evidence_status,
                "in_validation": context.in_validation,
                "verified": context.verified,
                "n_proposals": len(proposals),
                "extra_batches": extra_batches,
                "mean_likelihood": float(likelihood.mean()),
                "ess": ess,
                "ess_fraction": ess / len(proposals),
                "ess_target": ess_fraction if context.constrained else np.nan,
                "ess_target_absolute": ess_minimum if context.constrained else np.nan,
                "ess_target_met": ess_target_met if context.constrained else np.nan,
                "proposal_budget_exhausted": (
                    bool(
                        context.constrained
                        and not ess_target_met
                        and extra_batches >= max_extra_batches
                    )
                    if context.constrained
                    else np.nan
                ),
                "estimate_status": status,
                "back_substitution_ok": back_check,
                **predictive,
            }
        )
        if keep_estimates:
            prior_mean = pre_update.mean(axis=0)
            prior_quantiles = np.quantile(pre_update, [0.05, 0.95], axis=0)
            sd = np.sqrt(np.maximum(weights @ (proposals**2) - mean**2, 0.0))
            quantiles = _weighted_quantile(proposals, weights, (0.05, 0.95))
        for index, contestant_id in enumerate(ids if keep_estimates else []):
            estimate_rows.append(
                {
                    "season": context.season,
                    "week": context.week,
                    "event_id": context.event_id,
                    "contestant_id": contestant_id,
                    "celebrity_name": context.names[index],
                    "kind": context.kind,
                    "vote_weeks": context.vote_weeks,
                    "vote_scope": context.vote_scope,
                    "evidence_status": context.evidence_status,
                    "judge_total": context.judge_total[index],
                    "judge_share": context.judge_share[index],
                    "prior_share": prior_mean[index],
                    "prior_lo90": prior_quantiles[0, index],
                    "prior_hi90": prior_quantiles[1, index],
                    "prior_width90": prior_quantiles[1, index]
                    - prior_quantiles[0, index],
                    "fan_share": mean[index],
                    "fan_sd": sd[index],
                    "fan_lo90": quantiles[0, index],
                    "fan_hi90": quantiles[1, index],
                    "interval_width90": quantiles[1, index]
                    - quantiles[0, index],
                    "fan_share_representative": representative[index],
                    "standard_votes_10000": 10000 * mean[index],
                    "standard_votes_lo90": 10000 * quantiles[0, index],
                    "standard_votes_hi90": 10000 * quantiles[1, index],
                    "estimate_status": status,
                }
            )
        if weight_sum > 0:
            state_take = rng.choice(
                len(proposals),
                size=min(particle_state_size, len(proposals)),
                replace=True,
                p=weights,
            )
            previous[context.season] = (ids.copy(), proposals[state_take])
        else:
            previous[context.season] = (
                ids.copy(),
                proposals[:particle_state_size],
            )
        if keep_samples:
            posterior_rng = np.random.default_rng(export_posterior_seed)
            posterior_take = posterior_rng.choice(
                len(proposals),
                size=min(keep_posterior, len(proposals)),
                replace=True,
                p=weights,
            )
            samples[(context.season, context.week)] = WeekSamples(
                context=context,
                prior=retained_prior,
                posterior=proposals[posterior_take],
            )
        if verbose and len(weekly_rows) % 50 == 0:
            print(
                f"  filtered {len(weekly_rows)} events (S{context.season} "
                f"W{context.week})",
                flush=True,
            )
    estimates = pd.DataFrame(estimate_rows)
    weekly = pd.DataFrame(weekly_rows)
    return estimates, weekly, samples
