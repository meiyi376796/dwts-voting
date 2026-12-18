"""Paired voting-rule, controversy and policy-frontier analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contexts import EventContext, WeekSamples
from .rules import (
    champion_shares,
    combined_scores,
    decision_scores,
    fan_ranks,
    judge_zscore,
    sample_direct,
    sample_save,
)
from .statistics import season_bootstrap_ci

RULES = {
    "rank_direct": ("rank", "direct"),
    "rank_save": ("rank", "save"),
    "percentage_direct": ("percentage", "direct"),
    "percentage_save": ("percentage", "save"),
}
CASE_SEASONS = (2, 4, 11, 27)
CASE_NAMES = {
    2: "Jerry Rice",
    4: "Billy Ray Cyrus",
    11: "Bristol Palin",
    27: "Bobby Bones",
}


def regime_probabilities(sample: WeekSamples, regime: str) -> np.ndarray:
    """Return the requested particle cloud for one event."""
    if regime == "prior_predictive":
        return sample.prior
    if regime == "posterior":
        return sample.posterior
    raise ValueError(f"Unknown sampling regime: {regime}")


def eligible_rule_event(context: EventContext) -> bool:
    """Singles and confirmed direct sets share the counterfactual comparison."""
    return (
        context.kind == "elimination" and context.in_validation
        and (context.k_eliminated == 1 or context.mode == "direct")
    )


def rule_mask(
    judge_share: np.ndarray, fan_shares: np.ndarray, method: str, mode: str,
    k: int, tie_policy: str, gamma: float, u_tie: np.ndarray, u_choice: np.ndarray,
) -> np.ndarray:
    """Compute outcomes on a common set of candidate uniforms."""
    combined = combined_scores(judge_share, fan_shares, method)
    if mode == "direct":
        return sample_direct(
            combined, k, tie_policy, fan_shares, judge_share, u_tie
        )
    scores = decision_scores(combined, tie_policy, fan_shares, judge_share)
    z = judge_zscore(judge_share, axis=1 if judge_share.ndim == 2 else None)
    saved_out = sample_save(scores, z, gamma, u_tie, u_choice)
    mask = np.zeros_like(fan_shares, dtype=bool)
    mask[np.arange(len(mask)), saved_out] = True
    return mask


def _simulated_outcomes(
    context: EventContext,
    fan_shares: np.ndarray,
    u_tie: np.ndarray,
    u_choice: np.ndarray,
    gamma: float = 0.0,
    tie_policy: str = "uniform",
) -> dict[str, np.ndarray]:
    """Simulate the same lineup through each applicable rule."""
    k = context.k_eliminated
    outcomes = {}
    for label, (method, mode) in RULES.items():
        if k > 1 and mode == "save":
            continue
        mask = rule_mask(
            context.judge_share,
            fan_shares,
            method,
            mode,
            k,
            tie_policy,
            gamma,
            u_tie,
            u_choice,
        )
        outcomes[label] = np.argmax(mask, axis=1) if k == 1 else mask
    return outcomes


def _pair_difference(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Probability the two rules produce different eliminated sets."""
    if k == 1:
        return float(np.mean(a != b))
    return float(np.mean((a != b).any(axis=1)))


def compare_rules(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str = "prior_predictive",
    seed: int = 202620,
    n_bootstrap: int = 2000,
    gamma: float = 0.0,
    tie_policy: str = "uniform",
    single_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the four-rule paired comparison on eligible events."""
    rng = np.random.default_rng(seed)
    weekly_rows = []
    for _, sample in sorted(samples.items()):
        context = sample.context
        if not eligible_rule_event(context):
            continue
        if single_only and context.k_eliminated != 1:
            continue
        fan_shares = regime_probabilities(sample, regime)
        m, n = fan_shares.shape
        event_rng = np.random.default_rng([seed, context.season, context.week])
        u_tie = event_rng.random((m, n))
        u_choice = event_rng.random(m)
        outcomes = _simulated_outcomes(
            context, fan_shares, u_tie, u_choice, gamma, tie_policy
        )
        labels = sorted(outcomes)
        k = context.k_eliminated
        row = {
            "season": context.season,
            "week": context.week,
            "event_id": context.event_id,
            "method_era": context.method,
            "mode": context.mode,
            "evidence_status": context.evidence_status,
            "k_eliminated": k,
            "n_scenarios": m,
        }
        for a_idx in range(len(labels)):
            for b_idx in range(a_idx + 1, len(labels)):
                pair = f"{labels[a_idx]}__vs__{labels[b_idx]}"
                row[f"diff::{pair}"] = _pair_difference(
                    outcomes[labels[a_idx]], outcomes[labels[b_idx]], k
                )
        # Observed-outcome diagnostics under each rule (expected match).
        for label in labels:
            if k == 1:
                row[f"match::{label}"] = float(
                    np.mean(outcomes[label] == context.eliminated[0])
                )
            else:
                observed = np.zeros(n, dtype=bool)
                observed[list(context.eliminated)] = True
                row[f"match::{label}"] = float(
                    np.mean((outcomes[label] == observed[None, :]).all(axis=1))
                )
        weekly_rows.append(row)
    weekly = pd.DataFrame(weekly_rows)
    diff_columns = [c for c in weekly.columns if c.startswith("diff::")]
    season = (
        weekly.groupby("season")[diff_columns].mean().reset_index()
    )  # within-season averages
    summary_rows = []
    for column in diff_columns:
        values = season[column].dropna()
        if not len(values):
            continue
        boot = season_bootstrap_ci(values.to_numpy(), n_bootstrap, rng)
        summary_rows.append(
            {
                "comparison": column.replace("diff::", ""),
                "n_seasons": len(values),
                "n_events": int(weekly[column].notna().sum()),
                "week_weighted_mean": weekly[column].mean(),
                "equal_season_mean": values.mean(),
                "ci_low": boot[0],
                "ci_high": boot[1],
                "ci_method": f"season block bootstrap B={n_bootstrap}",
            }
        )
    summary = pd.DataFrame(summary_rows)
    return weekly, season, summary


def channel_alignment(
    values: np.ndarray, eliminated_mask: np.ndarray
) -> np.ndarray:
    """Per scenario: share of cross pairs ordered with the channel."""
    n = values.shape[1]
    ranks = fan_ranks(values)
    k = eliminated_mask.sum(axis=1)
    # Sum of cross-pair wins equals the rank sum less within-eliminated pairs.
    total = (ranks * eliminated_mask).sum(axis=1) - k * (k + 1) / 2.0
    denom = k * (n - k)
    return np.divide(total, denom, out=np.full(len(k), np.nan), where=denom > 0)


def alignment_metrics(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str = "prior_predictive",
    seed: int = 202621,
    n_bootstrap: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute judge/fan alignment A_J, A_F per rule, equal-season aggregated."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, sample in sorted(samples.items()):
        context = sample.context
        if not eligible_rule_event(context) or context.k_eliminated != 1:
            continue
        fan_shares = regime_probabilities(sample, regime)
        m, n = fan_shares.shape
        u_tie = rng.random((m, n))
        u_choice = rng.random(m)
        outcomes = _simulated_outcomes(context, fan_shares, u_tie, u_choice)
        for label, outcome in outcomes.items():
            mask = np.zeros((m, n), dtype=bool)
            mask[np.arange(m), outcome] = True
            a_judge = channel_alignment(
                np.broadcast_to(context.judge_share, (m, n)), mask
            )
            a_fan = channel_alignment(fan_shares, mask)
            rows.append(
                {
                    "season": context.season,
                    "week": context.week,
                    "event_id": context.event_id,
                    "rule": label,
                    "k_eliminated": context.k_eliminated,
                    "alignment_judge": np.nanmean(a_judge),
                    "alignment_fan": np.nanmean(a_fan),
                }
            )
    weekly = pd.DataFrame(rows)
    season = (
        weekly.groupby(["season", "rule"])[["alignment_judge", "alignment_fan"]]
        .mean()
        .reset_index()
    )
    summary_rows = []
    for rule, group in season.groupby("rule"):
        judge_ci = season_bootstrap_ci(
            group.alignment_judge.to_numpy(), n_bootstrap, rng
        )
        fan_ci = season_bootstrap_ci(
            group.alignment_fan.to_numpy(), n_bootstrap, rng
        )
        summary_rows.append(
            {
                "rule": rule,
                "n_seasons": len(group),
                "n_events": int(weekly.rule.eq(rule).sum()),
                "alignment_judge": group.alignment_judge.mean(),
                "alignment_judge_ci": judge_ci,
                "alignment_fan": group.alignment_fan.mean(),
                "alignment_fan_ci": fan_ci,
            }
        )
    return weekly, pd.DataFrame(summary_rows)


def controlled_transfers(
    fan_shares: np.ndarray,
    judge_share: np.ndarray,
    delta: float,
    n_replicates: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample base rows and one-point transfer moves shared across rules."""
    m, n = fan_shares.shape
    take = min(n_replicates, m)
    base_index = rng.choice(m, size=take, replace=False)
    fans = fan_shares[base_index]
    receivers = rng.integers(0, n, size=take)
    providers = (receivers + rng.integers(1, n, size=take)) % n
    judge = np.broadcast_to(judge_share, (take, n))
    delta_star = np.minimum(
        delta,
        np.minimum(
            judge[np.arange(take), providers],
            fans[np.arange(take), providers],
        ),
    )
    move = np.zeros((take, n))
    move[np.arange(take), receivers] = 1.0
    move[np.arange(take), providers] = -1.0
    move *= delta_star[:, None]
    return base_index, fans, move, delta_star


def perturbation_flips(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str = "prior_predictive",
    delta: float = 0.01,
    n_replicates: int = 4000,
    seed: int = 202622,
    n_bootstrap: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure per-channel flip rates under controlled one-point transfers."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, sample in sorted(samples.items()):
        context = sample.context
        if not eligible_rule_event(context):
            continue
        if context.k_eliminated != 1:
            continue  # flips defined on ordinary single eliminations
        fan_shares = regime_probabilities(sample, regime)
        n = fan_shares.shape[1]
        _, fans, move, delta_star = controlled_transfers(
            fan_shares, context.judge_share, delta, n_replicates, rng
        )
        take = len(fans)
        u_tie = rng.random((take, n))
        u_choice = rng.random(take)
        judge = np.broadcast_to(context.judge_share, (take, n))
        row = {
            "season": context.season,
            "week": context.week,
            "event_id": context.event_id,
            "n_replicates": take,
            "mean_transfer": float(delta_star.mean()),
        }
        for method in ["rank", "percentage"]:
            combined_j = combined_scores(context.judge_share, fans, method)
            combined_j_moved = combined_scores(
                judge + move, fans, method
            )
            combined_f_moved = combined_scores(
                context.judge_share, fans + move, method
            )
            for mode in ["direct", "save"]:
                if mode == "direct":
                    base = sample_direct(
                        combined_j, 1, "uniform", fans, context.judge_share, u_tie
                    )
                    out_j = sample_direct(
                        combined_j_moved, 1, "uniform", fans, judge + move, u_tie
                    )
                    out_f = sample_direct(
                        combined_f_moved,
                        1,
                        "uniform",
                        fans + move,
                        context.judge_share,
                        u_tie,
                    )
                else:
                    base = sample_save(
                        combined_j, context.judge_z, 0.0, u_tie, u_choice
                    )
                    out_j = sample_save(
                        combined_j_moved,
                        judge_zscore(judge + move, axis=1),
                        0.0,
                        u_tie,
                        u_choice,
                    )
                    out_f = sample_save(
                        combined_f_moved, context.judge_z, 0.0, u_tie, u_choice
                    )
                if mode == "direct":
                    row[f"phi_fan::{method}_direct"] = float(
                        np.mean((out_f != base).any(axis=1))
                    )
                    row[f"phi_judge::{method}_direct"] = float(
                        np.mean((out_j != base).any(axis=1))
                    )
                else:
                    row[f"phi_fan::{method}_save"] = float(np.mean(out_f != base))
                    row[f"phi_judge::{method}_save"] = float(np.mean(out_j != base))
        rows.append(row)
    weekly = pd.DataFrame(rows)
    phi_columns = [c for c in weekly.columns if c.startswith("phi_")]
    season = weekly.groupby("season")[phi_columns].mean().reset_index()
    summary_rows = []
    for method in ["rank", "percentage"]:
        for mode in ["direct", "save"]:
            fan_col = f"phi_fan::{method}_{mode}"
            judge_col = f"phi_judge::{method}_{mode}"
            if fan_col not in season:
                continue
            delta_values = (season[fan_col] - season[judge_col]).to_numpy()
            ci = season_bootstrap_ci(delta_values, n_bootstrap, rng)
            summary_rows.append(
                {
                    "rule": f"{method}_{mode}",
                    "n_seasons": season[fan_col].notna().sum(),
                    "phi_fan": season[fan_col].mean(),
                    "phi_judge": season[judge_col].mean(),
                    "delta_phi": delta_values.mean(),
                    "delta_phi_ci": ci,
                    "delta": delta,
                }
            )
    return weekly, pd.DataFrame(summary_rows)


def save_increment(
    context: EventContext,
    fan_shares: np.ndarray,
    u_tie: np.ndarray,
    u_choice: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-contestant risk change from adding a save, per method."""
    m, n = fan_shares.shape
    increments = {}
    for method in ["rank", "percentage"]:
        combined = combined_scores(context.judge_share, fan_shares, method)
        direct = sample_direct(
            combined, 1, "uniform", fan_shares, context.judge_share, u_tie
        )
        saved = sample_save(combined, context.judge_z, 0.0, u_tie, u_choice)
        saved_mask = np.zeros((m, n), dtype=bool)
        saved_mask[np.arange(m), saved] = True
        increments[method] = saved_mask.mean(axis=0) - direct.mean(axis=0)
    return increments


def controversial_cases(
    samples: dict[tuple[int, int], WeekSamples],
    estimates: pd.DataFrame,
    regimes: tuple[str, ...] = ("prior_predictive", "posterior"),
    seed: int = 202623,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabulate weekly four-rule risks and save increments for the four cases."""
    rng = np.random.default_rng(seed)
    summary_rows, weekly_rows = [], []
    raw_totals = None
    if "recorded_week_judge_total" in estimates:
        raw_totals = estimates.set_index(
            ["season", "week", "contestant_id"]
        )["recorded_week_judge_total"]
    for season, name in CASE_NAMES.items():
        person = estimates[
            estimates.season.eq(season) & estimates.celebrity_name.eq(name)
        ].sort_values("week")
        if person.empty:
            continue
        judge_last_weeks = 0
        judge_last_unique = 0
        for row in person.itertuples():
            sample = samples.get((season, int(row.week)))
            if sample is None:
                continue
            context = sample.context
            index = context.names.index(name)
            recorded = (
                np.array([
                    raw_totals.loc[(season, int(row.week), cid)]
                    for cid in context.contestant_ids
                ])
                if raw_totals is not None
                else context.judge_total
            )
            lowest = np.flatnonzero(np.isclose(recorded, recorded.min()))
            judge_last_weeks += int(index in lowest)
            judge_last_unique += int(len(lowest) == 1 and index == lowest[0])
            for regime in regimes:
                fan_shares = regime_probabilities(sample, regime)
                m, n = fan_shares.shape
                u_tie = rng.random((m, n))
                u_choice = rng.random(m)
                single = eligible_rule_event(context) and context.k_eliminated == 1
                if single:
                    outcomes = _simulated_outcomes(
                        context, fan_shares, u_tie, u_choice
                    )
                    risks = {
                        label: float(np.mean(outcome == index))
                        for label, outcome in outcomes.items()
                    }
                    increments = save_increment(
                        context, fan_shares, u_tie, u_choice
                    )
                else:
                    risks = {label: np.nan for label in RULES}
                    increments = {
                        method: np.full(n, np.nan)
                        for method in ["rank", "percentage"]
                    }
                weekly_rows.append(
                    {
                        "regime": regime,
                        "season": season,
                        "celebrity_name": name,
                        "week": int(row.week),
                        "kind": context.kind,
                        "judge_share": context.judge_share[index],
                        "recorded_week_judge_total": recorded[index],
                        "score_weeks": context.score_weeks,
                        "vote_weeks": context.vote_weeks,
                        "vote_scope": context.vote_scope,
                        "in_validation": context.in_validation,
                        "judge_rank_in_week": float(
                            pd.Series(-recorded)
                            .rank(method="average")
                            .iloc[index]
                        ),
                        "fan_share": fan_shares[:, index].mean(),
                        "fan_lo90": float(np.quantile(fan_shares[:, index], 0.05)),
                        "fan_hi90": float(np.quantile(fan_shares[:, index], 0.95)),
                        "is_judge_last": bool(index in lowest),
                        **{f"risk::{label}": value for label, value in risks.items()},
                        "save_increment_rank": increments["rank"][index],
                        "save_increment_percentage": increments["percentage"][index],
                    }
                )
        last_sample = samples.get((season, int(person.week.max())))
        placement = np.nan
        if last_sample is not None:
            last_context = last_sample.context
            if name in last_context.names:
                placement = last_context.placements[
                    last_context.names.index(name)
                ]
        case_weekly = pd.DataFrame(weekly_rows)
        mine = case_weekly[
            case_weekly.celebrity_name.eq(name) & case_weekly.season.eq(season)
        ]
        for regime in regimes:
            part = mine[mine.regime.eq(regime)]
            if not len(part):
                continue
            summary_rows.append(
                {
                    "regime": regime,
                    "season": season,
                    "celebrity_name": name,
                    "placement": int(placement),
                    "weeks": len(part),
                    "n_risk_weeks": int(part["risk::rank_direct"].notna().sum()),
                    "judge_last_weeks_including_ties": judge_last_weeks,
                    "judge_last_weeks_unique": judge_last_unique,
                    "mean_fan_share": part.fan_share.mean(),
                    **{
                        f"mean_risk::{label}": part[f"risk::{label}"].mean()
                        for label in RULES
                        if f"risk::{label}" in part
                    },
                    "mean_save_increment_rank": part.save_increment_rank.mean(),
                    "mean_save_increment_percentage": (
                        part.save_increment_percentage.mean()
                    ),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(weekly_rows)


def finale_rule_comparison(
    samples: dict[tuple[int, int], WeekSamples],
    regimes: tuple[str, ...] = ("prior_predictive", "posterior"),
) -> pd.DataFrame:
    """Compare finale placements under both combination methods on fixed lineups."""
    rows = []
    for _, sample in sorted(samples.items()):
        context = sample.context
        if not sample.finale or not context.in_validation:
            continue
        actual_champion = context.finale_order[0]
        for regime in regimes:
            fan_shares = regime_probabilities(sample, regime)
            for method in ["rank", "percentage"]:
                combined = combined_scores(
                    context.judge_share, fan_shares, method
                )
                scores = decision_scores(
                    combined,
                    context.tie_policy,
                    fan_shares,
                    context.judge_share,
                )
                champion_probability = champion_shares(scores)
                positions = fan_ranks(scores)
                modal = np.isclose(
                    champion_probability,
                    champion_probability.max(),
                    atol=1e-12,
                    rtol=0.0,
                )
                rows.append(
                    {
                        "regime": regime,
                        "season": context.season,
                        "event_id": context.event_id,
                        "method": method,
                        "historical_method": context.method,
                        "is_historical_method": method == context.method,
                        "n_finalists": context.n,
                        "champion_probability": champion_probability[actual_champion],
                        "modal_is_actual": bool(modal[actual_champion]),
                        "modal_hit_credit": float(modal[actual_champion] / modal.sum()),
                        "actual_champion_mean_rank": positions[
                            :, actual_champion
                        ].mean(),
                    }
                )
    return pd.DataFrame(rows)
