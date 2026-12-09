"""Vote-gap compression policy evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contexts import EventContext, WeekSamples
from .counterfactual import (
    CASE_SEASONS,
    channel_alignment,
    controlled_transfers,
    regime_probabilities,
)
from .rules import combined_scores, sample_direct
from .statistics import season_bootstrap_ci

NU_GRID = (0.6, 0.8, 0.9, 1.0)
TOLERANCES = (0.0, 0.02, 0.05)


def compressed_shares(fan_shares: np.ndarray, nu: float) -> np.ndarray:
    """p~_i = p_i^nu / sum p^nu; nu = 1 is the identity."""
    fan_shares = np.atleast_2d(np.asarray(fan_shares, dtype=float))
    if nu <= 0:
        raise ValueError("nu must be positive")
    powered = np.power(fan_shares, nu)
    return powered / powered.sum(axis=1, keepdims=True)


def _rule_outcomes(
    context: EventContext,
    fan_shares: np.ndarray,
    nu: float,
    u_tie: np.ndarray,
) -> np.ndarray:
    """Eliminated masks under the nu-rule (direct, fan-first ties)."""
    compressed = compressed_shares(fan_shares, nu)
    combined = combined_scores(context.judge_share, compressed, "percentage")
    return sample_direct(
        combined,
        context.k_eliminated,
        "fan_first",
        compressed,
        context.judge_share,
        u_tie,
    )


def evaluate_policy_grid(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str = "prior_predictive",
    nu_grid: tuple[float, ...] = NU_GRID,
    delta: float = 0.01,
    n_replicates: int = 1200,
    seed: int = 202640,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate alignment and flip metrics for every nu, per event and per season."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, sample in sorted(samples.items()):
        context = sample.context
        if context.kind != "elimination" or not context.in_validation:
            continue
        fan_shares = regime_probabilities(sample, regime)
        m, n = fan_shares.shape
        u_tie = rng.random((m, n))
        judge = np.broadcast_to(context.judge_share, (m, n))
        row = {
            "season": context.season,
            "week": context.week,
            "event_id": context.event_id,
            "k_eliminated": context.k_eliminated,
            "n_scenarios": m,
        }
        for nu in nu_grid:
            outcomes = _rule_outcomes(context, fan_shares, nu, u_tie)
            row[f"alignment_judge::{nu}"] = np.nanmean(
                channel_alignment(judge, outcomes)
            )
            row[f"alignment_fan::{nu}"] = np.nanmean(
                channel_alignment(fan_shares, outcomes)
            )
            if context.k_eliminated == 1:
                base_index, fans, move, _ = controlled_transfers(
                    fan_shares, context.judge_share, delta, n_replicates, rng
                )
                take = len(fans)
                u_rep = rng.random((take, n))
                base = _rule_outcomes(context, fans, nu, u_rep)
                flipped_fan = _rule_outcomes(context, fans + move, nu, u_rep)
                judge_moved = judge[base_index] + move
                compressed = compressed_shares(fans, nu)
                combined_j = combined_scores(judge_moved, compressed, "percentage")
                flipped_judge = sample_direct(
                    combined_j,
                    1,
                    "fan_first",
                    compressed,
                    judge_moved,
                    u_rep,
                )
                row[f"phi_fan::{nu}"] = float(
                    np.mean((flipped_fan != base).any(axis=1))
                )
                row[f"phi_judge::{nu}"] = float(
                    np.mean((flipped_judge != base).any(axis=1))
                )
        rows.append(row)
    weekly = pd.DataFrame(rows)
    season_rows = []
    metric_columns = [
        c
        for c in weekly.columns
        if c.startswith(("alignment_", "phi_"))
    ]
    for season, group in weekly.groupby("season"):
        record = {"season": season, "n_events": len(group)}
        for column in metric_columns:
            record[column] = group[column].mean()
        season_rows.append(record)
    return weekly, pd.DataFrame(season_rows)


def _scope_mask(seasons: pd.Series, scope: str) -> pd.Series:
    """Season mask for one evaluation scope."""
    if scope == "development":
        return seasons.between(1, 21) & ~seasons.isin(CASE_SEASONS)
    if scope == "holdout":
        return seasons.between(22, 34) & ~seasons.isin(CASE_SEASONS)
    if scope == "cases":
        return seasons.isin(CASE_SEASONS)
    return pd.Series(True, index=seasons.index)


def _summaries(season_table: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Mean metrics per nu within one evaluation scope."""
    subset = season_table[_scope_mask(season_table.season, scope)]
    rows = []
    nu_columns = {
        column.split("::")[1]
        for column in season_table.columns
        if "::" in column
    }
    for nu in sorted(nu_columns, key=float):
        record = {"scope": scope, "nu": float(nu), "n_seasons": len(subset)}
        for prefix in ["alignment_judge", "alignment_fan", "phi_fan", "phi_judge"]:
            column = f"{prefix}::{nu}"
            record[prefix] = subset[column].mean() if column in subset else np.nan
        record["phi_mean"] = np.nanmean([record["phi_fan"], record["phi_judge"]])
        rows.append(record)
    return pd.DataFrame(rows)


def select_nu(
    season_table: pd.DataFrame,
    tolerance: float = 0.02,
) -> dict:
    """Select nu on development seasons with a fixed tolerance."""
    dev = _summaries(season_table, "development").set_index("nu")
    if 1.0 not in dev.index:
        raise ValueError("nu = 1 baseline missing from the grid")
    baseline_fan = dev.loc[1.0, "alignment_fan"]
    baseline_phi = dev.loc[1.0, "phi_mean"]
    feasible = dev[
        (dev.alignment_fan >= baseline_fan - tolerance - 1e-12)
        & (dev.phi_mean <= baseline_phi + tolerance + 1e-12)
    ]
    if not len(feasible):
        return {
            "nu_star": 1.0,
            "feasible_grid": [],
            "tolerance": tolerance,
            "reason": "no candidate passed; keep the equal-weight baseline",
        }
    best = feasible.alignment_judge.max()
    nu_star = float(max(feasible.index[feasible.alignment_judge >= best - 1e-12]))
    return {
        "nu_star": nu_star,
        "feasible_grid": sorted(float(v) for v in feasible.index),
        "tolerance": tolerance,
        "development_alignment_judge": {
            float(k): float(v) for k, v in dev.alignment_judge.items()
        },
        "development_alignment_fan": {
            float(k): float(v) for k, v in dev.alignment_fan.items()
        },
        "development_phi_mean": {
            float(k): float(v) for k, v in dev.phi_mean.items()
        },
    }


def holdout_evaluation(
    season_table: pd.DataFrame,
    nu_star: float,
    tolerance: float = 0.02,
    n_bootstrap: int = 2000,
    seed: int = 202641,
) -> dict:
    """Evaluate the locked nu on holdout seasons 22-34."""
    rng = np.random.default_rng(seed)
    holdout = season_table[_scope_mask(season_table.season, "holdout")].copy()
    delta_judge = (
        holdout[f"alignment_judge::{nu_star}"] - holdout["alignment_judge::1.0"]
    ).to_numpy()
    delta_fan = (
        holdout[f"alignment_fan::{nu_star}"] - holdout["alignment_fan::1.0"]
    ).to_numpy()
    phi_star = holdout[[f"phi_fan::{nu_star}", f"phi_judge::{nu_star}"]].mean(
        axis=1, skipna=True
    )
    phi_base = holdout[["phi_fan::1.0", "phi_judge::1.0"]].mean(
        axis=1, skipna=True
    )
    delta_phi = (phi_star - phi_base).to_numpy()

    judge_ci = season_bootstrap_ci(
        delta_judge[np.isfinite(delta_judge)], n_bootstrap, rng
    )
    adopt = bool(
        np.isfinite(judge_ci[0])
        and judge_ci[0] > 0
        and np.nanmean(delta_fan) >= -tolerance
        and np.nanmean(delta_phi) <= tolerance
    )
    return {
        "nu_star": nu_star,
        "tolerance": tolerance,
        "n_holdout_seasons": int(holdout.season.nunique()),
        "delta_alignment_judge": float(np.nanmean(delta_judge)),
        "delta_alignment_judge_ci": judge_ci,
        "delta_alignment_fan": float(np.nanmean(delta_fan)),
        "delta_phi_mean": float(np.nanmean(delta_phi)),
        "adopt": adopt,
        "decision_rule": (
            "Adopt iff holdout delta judge-alignment bootstrap CI lower bound "
            "> 0 and fan-alignment drop and flip-rate rise stay within tolerance."
        ),
    }


def policy_analysis(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str = "prior_predictive",
    nu_grid: tuple[float, ...] = NU_GRID,
    tolerances: tuple[float, ...] = TOLERANCES,
    seed: int = 202640,
) -> dict:
    """Run the full compression-policy evaluation."""
    _, season_table = evaluate_policy_grid(
        samples, regime=regime, nu_grid=nu_grid, seed=seed
    )
    scope_tables = pd.concat(
        [
            _summaries(season_table, scope)
            for scope in ["development", "holdout", "cases", "all"]
        ],
        ignore_index=True,
    )
    selections = {tol: select_nu(season_table, tol) for tol in tolerances}
    main = selections.get(0.02) or selections[tolerances[0]]
    evaluation = holdout_evaluation(
        season_table, main["nu_star"], tolerance=0.02
    )
    return {
        "season_table": season_table,
        "scope_table": scope_tables,
        "selections": selections,
        "holdout": evaluation,
    }
