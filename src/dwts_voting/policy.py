"""Paired evaluation of vote compression and historical rule baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contexts import EventContext, WeekSamples
from .counterfactual import (
    CASE_SEASONS,
    RULES,
    channel_alignment,
    controlled_transfers,
    regime_probabilities,
    rule_mask,
)
from .rules import (
    champion_shares,
    combined_scores,
    decision_scores,
    fan_ranks,
)
from .statistics import season_bootstrap_ci

NU_GRID = (0.6, 0.8, 0.9, 1.0)
TOLERANCES = (0.0, 0.02, 0.05)
METRICS = ("alignment_judge", "alignment_fan", "phi_fan", "phi_judge")


def compressed_shares(fan_shares: np.ndarray, nu: float) -> np.ndarray:
    """Power-compress relative vote differences and keep the simplex."""
    fan_shares = np.atleast_2d(np.asarray(fan_shares, dtype=float))
    if nu <= 0:
        raise ValueError("nu must be positive")
    if nu == 1.0:
        return fan_shares
    powered = np.power(fan_shares, nu)
    return powered / powered.sum(axis=1, keepdims=True)


def _outcome(
    label: float | str,
    judge: np.ndarray,
    fans: np.ndarray,
    u_tie: np.ndarray,
    u_choice: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Elimination mask for one policy label on common uniforms."""
    if isinstance(label, str):
        method, mode = RULES[label]
    else:
        method, mode = "percentage", "direct"
        fans = compressed_shares(fans, label)
    return rule_mask(
        judge, fans, method, mode, 1, "fan_first", gamma, u_tie, u_choice
    )


def evaluate_policy_grid(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str = "prior_predictive",
    nu_grid: tuple[float, ...] = NU_GRID,
    delta: float = 0.01,
    n_replicates: int = 1200,
    seed: int = 202640,
    gamma: float = 0.0,
    include_historical: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every candidate on common single-exit weeks and paired transfers."""
    labels = (*nu_grid, *RULES) if include_historical else nu_grid
    rows = []
    for _, sample in sorted(samples.items()):
        context = sample.context
        if (
            context.kind != "elimination"
            or not context.in_validation
            or context.k_eliminated != 1
        ):
            continue
        rng = np.random.default_rng([seed, context.season, context.week])
        fans = regime_probabilities(sample, regime)
        m, n = fans.shape
        j = context.judge_share
        judge = np.broadcast_to(j, (m, n))
        u_tie = rng.random((m, n))
        u_choice = rng.random(m)
        indices, base_fans, move, effective = controlled_transfers(
            fans, j, delta, n_replicates, rng
        )
        perturbed_tie = u_tie[indices]
        perturbed_choice = u_choice[indices]
        row = {
            "season": context.season,
            "week": context.week,
            "event_id": context.event_id,
            "k_eliminated": context.k_eliminated,
            "n_scenarios": m,
            "n_transfer_draws": len(indices),
            "mean_transfer": float(effective.mean()),
        }
        for label in labels:
            base = _outcome(label, j, fans, u_tie, u_choice, gamma)
            moved_fan = _outcome(
                label, j, base_fans + move, perturbed_tie, perturbed_choice, gamma
            )
            moved_judge = _outcome(
                label,
                judge[indices] + move,
                base_fans,
                perturbed_tie,
                perturbed_choice,
                gamma,
            )
            row.update({
                f"alignment_judge::{label}": float(
                    channel_alignment(judge, base).mean()
                ),
                f"alignment_fan::{label}": float(
                    channel_alignment(fans, base).mean()
                ),
                f"phi_fan::{label}": float(
                    np.mean((moved_fan != base[indices]).any(axis=1))
                ),
                f"phi_judge::{label}": float(
                    np.mean((moved_judge != base[indices]).any(axis=1))
                ),
            })
        rows.append(row)
    weekly = pd.DataFrame(rows)
    columns = [column for column in weekly if "::" in column]
    if weekly.empty:
        return weekly, pd.DataFrame(columns=["season", "n_events"])
    means = weekly.groupby("season")[columns].mean()
    means.insert(0, "n_events", weekly.groupby("season").size())
    return weekly, means.reset_index()


def _scope_mask(seasons: pd.Series, scope: str) -> pd.Series:
    """Season mask for one policy evaluation scope."""
    if scope == "development":
        return seasons.between(1, 21) & ~seasons.isin(CASE_SEASONS)
    if scope == "holdout":
        return seasons.between(22, 34) & ~seasons.isin(CASE_SEASONS)
    if scope == "cases":
        return seasons.isin(CASE_SEASONS)
    return pd.Series(True, index=seasons.index)


def _summaries(season_table: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Mean metrics per policy label within one evaluation scope."""
    subset = season_table[_scope_mask(season_table.season, scope)]
    labels = {
        column.split("::")[1] for column in season_table if "::" in column
    }
    rows = []
    for label in sorted(
        labels,
        key=lambda item: (
            item in RULES,
            float(item) if item not in RULES else item,
        ),
    ):
        row = {
            "scope": scope,
            "nu": float(label) if label not in RULES else np.nan,
            "rule": label if label in RULES else "vote_compression",
            "n_seasons": int(len(subset)),
            "n_events": int(subset.n_events.sum()),
        }
        row.update({key: subset[f"{key}::{label}"].mean() for key in METRICS})
        row["phi_mean"] = 0.5 * (row["phi_fan"] + row["phi_judge"])
        rows.append(row)
    return pd.DataFrame(rows)


def select_nu(season_table: pd.DataFrame, tolerance: float = 0.02) -> dict:
    """Select an exponent from pre-outcome development observations."""
    dev = _summaries(season_table, "development").dropna(subset="nu")
    dev = dev.set_index("nu")
    if 1.0 not in dev.index:
        raise ValueError("nu = 1 baseline missing from the grid")
    feasible = dev[
        (dev.alignment_fan >= dev.loc[1.0, "alignment_fan"] - tolerance - 1e-12)
        & (dev.phi_mean <= dev.loc[1.0, "phi_mean"] + tolerance + 1e-12)
    ]
    best = feasible.alignment_judge.max()
    chosen = feasible.index[feasible.alignment_judge >= best - 1e-12]
    nu_star = float(max(chosen, default=1.0))
    return {
        "nu_star": nu_star,
        "tolerance": tolerance,
        "feasible_grid": sorted(float(value) for value in feasible.index),
        "development_alignment_judge": dev.alignment_judge.to_dict(),
        "development_alignment_fan": dev.alignment_fan.to_dict(),
        "development_phi_mean": dev.phi_mean.to_dict(),
    }


def holdout_evaluation(
    season_table: pd.DataFrame,
    nu_star: float | str,
    tolerance: float = 0.02,
    n_bootstrap: int = 2000,
    seed: int = 202641,
) -> dict:
    """Compare one fixed rule with uncompressed percentages on paired seasons."""
    rng = np.random.default_rng(seed)
    holdout = season_table[_scope_mask(season_table.season, "holdout")]
    differences = {
        key: (holdout[f"{key}::{nu_star}"] - holdout[f"{key}::1.0"]).to_numpy()
        for key in METRICS
    }
    differences["phi_mean"] = (differences["phi_fan"] + differences["phi_judge"]) / 2
    judge_ci = season_bootstrap_ci(
        differences["alignment_judge"], n_bootstrap, rng
    )
    delta_fan = float(differences["alignment_fan"].mean())
    delta_phi = float(differences["phi_mean"].mean())
    return {
        "nu_star": nu_star,
        "tolerance": tolerance,
        "n_holdout_seasons": int(len(holdout)),
        "n_holdout_events": int(holdout.n_events.sum()),
        "delta_alignment_judge": float(differences["alignment_judge"].mean()),
        "delta_alignment_judge_ci": judge_ci,
        "delta_alignment_fan": delta_fan,
        "delta_phi_mean": delta_phi,
        "adopt": bool(
            np.isfinite(judge_ci[0])
            and judge_ci[0] > 0
            and delta_fan >= -tolerance
            and delta_phi <= tolerance
        ),
    }


def policy_analysis(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str = "prior_predictive",
    nu_grid: tuple[float, ...] = NU_GRID,
    tolerances: tuple[float, ...] = TOLERANCES,
    seed: int = 202640,
    locked_selections: dict | None = None,
    gamma: float = 0.0,
    include_historical: bool = True,
) -> dict:
    """Lock the primary development choice and compare it on holdout and cases."""
    weekly, season_table = evaluate_policy_grid(
        samples,
        regime=regime,
        nu_grid=nu_grid,
        seed=seed,
        gamma=gamma,
        include_historical=include_historical,
    )
    summaries = pd.concat(
        [
            _summaries(season_table, scope)
            for scope in ("development", "holdout", "cases", "all")
        ],
        ignore_index=True,
    )
    selections = locked_selections
    if selections is None:
        selections = {tol: select_nu(season_table, tol) for tol in tolerances}
    by_tolerance = {
        float(tol): holdout_evaluation(season_table, item["nu_star"], float(tol))
        for tol, item in selections.items()
    }
    return {
        "weekly_table": weekly,
        "season_table": season_table,
        "scope_table": summaries[summaries.rule.eq("vote_compression")],
        "historical_scope_table": summaries[
            ~summaries.rule.eq("vote_compression")
        ],
        "selections": selections,
        "holdout_by_tolerance": by_tolerance,
        "holdout": (
            by_tolerance[0.02]
            if 0.02 in by_tolerance
            else next(iter(by_tolerance.values()))
        ),
        "historical_holdout": pd.DataFrame(
            [holdout_evaluation(season_table, label) for label in RULES]
            if include_historical
            else []
        ),
    }


def finale_policy(
    samples: dict[tuple[int, int], WeekSamples],
    regime: str,
    nu_grid: tuple[float, ...] = NU_GRID,
) -> pd.DataFrame:
    """Evaluate compression on verified finalist lineups, with fan-first ties."""
    rows = []
    for sample in samples.values():
        context: EventContext = sample.context
        if not sample.finale or not context.in_validation:
            continue
        fans = regime_probabilities(sample, regime)
        champion = context.finale_order[0]
        for nu in nu_grid:
            compressed = compressed_shares(fans, nu)
            scores = decision_scores(
                combined_scores(context.judge_share, compressed, "percentage"),
                "fan_first",
                compressed,
                context.judge_share,
            )
            rows.append(
                dict(
                    season=context.season,
                    week=context.week,
                    event_id=context.event_id,
                    winner=context.names[champion],
                    nu=nu,
                    regime=regime,
                    champion_probability=champion_shares(scores)[champion],
                    actual_champion_mean_rank=fan_ranks(scores)[:, champion].mean(),
                )
            )
    return pd.DataFrame(rows)
