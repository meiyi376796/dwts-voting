"""Simulation-based recovery checks with known latent fan shares.

These experiments validate implementation and recovery under stated scenarios;
they do not prove that the real audience follows the same data-generating
process.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .filter import infer
from .rules import (
    combined_scores,
    judge_zscore,
    sample_direct,
    sample_save,
    season_policy,
)

SCENARIOS = ("generative", "local_popularity_shock", "persistent_misspecification")


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax of a one-dimensional logit vector."""
    shifted = logits - logits.max()
    values = np.exp(shifted)
    return values / values.sum()


def _simulate_elimination(
    judge_share: np.ndarray,
    fan_share: np.ndarray,
    season: int,
    rng: np.random.Generator,
) -> int:
    """One draw from the actual rules engine (single eliminations)."""
    policy = season_policy(season)
    combined = combined_scores(judge_share, fan_share[None, :], policy.method)
    u_tie = rng.random((1, len(judge_share)))
    if policy.mode == "save":
        z = judge_zscore(judge_share)
        return int(sample_save(combined, z, 0.0, u_tie, rng.random(1))[0])
    mask = sample_direct(
        combined, 1, policy.tie_policy, fan_share[None, :], judge_share, u_tie
    )
    return int(np.argmax(mask[0]))


def build_synthetic_panel(
    parameters: dict[str, float],
    scenario: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create 19 independent seasons spanning all three historical rule eras."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown calibration scenario: {scenario}")
    rng = np.random.default_rng(seed)
    beta, rho, kappa = (parameters[key] for key in ["beta", "rho", "kappa"])
    seasons = (
        [(1, 5), (2, 5)]
        + [(season, 5) for season in range(3, 13)]
        + [(season, 5) for season in range(28, 35)]
    )
    rows = []
    event_rows = []
    for season, n_weeks in seasons:
        policy = season_policy(season)
        n = 8
        ids = [f"SIM-{scenario}-{season}-C{index:02d}" for index in range(n)]
        names = [f"Contestant {index + 1}" for index in range(n)]
        skill = rng.normal(0, 0.45, n)
        persistent_popularity = rng.normal(0, 1.25, n)
        shock_index = int(np.argmin(skill))
        previous = {index: 1 / n for index in range(n)}
        active = list(range(n))
        for week in range(1, n_weeks + 1):
            current = len(active)
            judge_logits = skill[active] + rng.normal(0, 0.25, current)
            judge_share = _softmax(judge_logits)
            judge_total = 30 * judge_share
            if scenario == "persistent_misspecification":
                q = _softmax(persistent_popularity[active] + 0.15 * judge_logits)
            else:
                log_judge = np.log(judge_share)
                previous_values = np.array([previous[index] for index in active])
                log_previous = np.log(np.maximum(previous_values, 1e-10))
                logits = beta * (log_judge - log_judge.mean()) + rho * (
                    log_previous - log_previous.mean()
                )
                if scenario == "local_popularity_shock" and week >= 2:
                    local_index = (
                        active.index(shock_index)
                        if shock_index in active
                        else int(np.argmin(judge_total))
                    )
                    logits[local_index] += np.log(6.0)
                q = _softmax(logits)
            fan_share = rng.dirichlet(kappa * q)
            finale = week == n_weeks
            if finale:
                eliminated_local = None
                # Placements follow the combined ordering of the true shares,
                # so the finale ordering likelihood is well defined.
                combined = combined_scores(
                    judge_share, fan_share[None, :], policy.method
                )[0]
                order = np.argsort(-combined, kind="stable")
                finale_placements = np.empty(current, dtype=int)
                finale_placements[order] = np.arange(1, current + 1)
            else:
                eliminated_local = _simulate_elimination(
                    judge_share, fan_share, season, rng
                )
            event_rows.append(
                {
                    "event_id": f"SIM{season:02d}-W{week:02d}-{scenario}",
                    "season": season,
                    "week": week,
                    "kind": "finale" if finale else (
                        "elimination" if eliminated_local is not None else "none"
                    ),
                    "method": policy.method,
                    "mode": "ordering" if finale else (
                        policy.mode if eliminated_local is not None else "none"
                    ),
                    "tie_policy": policy.tie_policy,
                    "mode_verified": True,
                    "score_weeks": str(week),
                    "n_candidates": current,
                    "candidate_ids": "|".join(ids[i] for i in active),
                    "k_eliminated": 0 if finale else (
                        1 if eliminated_local is not None else 0
                    ),
                    "eliminated_ids": (
                        ids[active[eliminated_local]]
                        if eliminated_local is not None
                        else ""
                    ),
                    "eliminated_names": "",
                    "finalist_names": "",
                    "verified": True,
                    "in_validation": bool(finale or eliminated_local is not None),
                    "likelihood_one": False,
                    "notes": "synthetic",
                }
            )
            for local_index, original_index in enumerate(active):
                rows.append(
                    {
                        "contestant_id": ids[original_index],
                        "season": season,
                        "week": week,
                        "celebrity_name": names[original_index],
                        "judge_share": judge_share[local_index],
                        "judge_total": judge_total[local_index],
                        "judge_avg": judge_total[local_index] / 3.0,
                        "is_eliminated": local_index == eliminated_local,
                        "is_finale_week": finale,
                        "is_finalist": finale,
                        "placement": (
                            int(finale_placements[local_index])
                            if finale
                            else original_index + 1
                        ),
                        "true_fan_share": fan_share[local_index],
                        "scenario": scenario,
                    }
                )
            for local_index, original_index in enumerate(active):
                previous[original_index] = fan_share[local_index]
            if eliminated_local is not None:
                active.pop(eliminated_local)
    return pd.DataFrame(rows), pd.DataFrame(event_rows)


def _summary(detail: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate recovery metrics per calibration scenario."""
    rows = []
    for scenario_index, (scenario, group) in enumerate(
        detail.groupby("scenario", sort=False)
    ):
        by_week = group.groupby(["batch", "season", "week"])
        correlation = by_week[["true_fan_share", "fan_share"]].apply(
            lambda values: spearmanr(
                values["true_fan_share"], values["fan_share"]
            ).statistic
        )
        scenario_weekly = weekly[weekly.scenario.eq(scenario)]
        coverage = (group.true_fan_share >= group.fan_lo90) & (
            group.true_fan_share <= group.fan_hi90
        )
        clusters = coverage.groupby([group.batch, group.season]).agg(["sum", "size"])
        rng = np.random.default_rng(202641 + scenario_index)
        take = rng.integers(0, len(clusters), size=(2000, len(clusters)))
        covered_counts = clusters["sum"].to_numpy()[take].sum(axis=1)
        total_counts = clusters["size"].to_numpy()[take].sum(axis=1)
        resampled_coverage = covered_counts / total_counts
        error = group.fan_share - group.true_fan_share
        validated = scenario_weekly[scenario_weekly.in_validation]
        rows.append(
            {
                "scenario": scenario,
                "evidence_level": "synthetic_recovery_not_real_world_validation",
                "n_batches": int(group.batch.nunique()),
                "n_weeks": len(scenario_weekly),
                "n_contestant_weeks": len(group),
                "share_mae": error.abs().mean(),
                "share_rmse": np.sqrt(np.mean(error**2)),
                "vote_index_rmse_10000": 10000 * np.sqrt(np.mean(error**2)),
                "coverage_90": coverage.mean(),
                "coverage_standard_error": resampled_coverage.std(ddof=1),
                "coverage_ci_low": np.quantile(resampled_coverage, 0.025),
                "coverage_ci_high": np.quantile(resampled_coverage, 0.975),
                "coverage_se_method": "season_cluster_bootstrap",
                "n_independent_simulated_seasons": len(clusters),
                "mean_interval_width90": group.interval_width90.mean(),
                "mean_weekly_spearman": correlation.mean(),
                "rolling_elimination_hit_rate": validated[
                    validated.kind.eq("elimination")
                ].pred_hit.mean(),
                "prior_fallback_weeks": int(
                    scenario_weekly.estimate_status.eq(
                        "prior_fallback_no_compatible_draw"
                    ).sum()
                ),
                "mean_likelihood": scenario_weekly.mean_likelihood.mean(),
            }
        )
    return pd.DataFrame(rows)


def simulate_calibration(
    parameters: dict[str, float],
    batches: int = 2,
    draws: int = 5000,
    seed: int = 202603,
    scenarios: tuple[str, ...] = SCENARIOS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run known-truth simulations and return summary, estimates and diagnostics."""
    details, weekly_outputs = [], []
    for scenario_index, scenario in enumerate(scenarios):
        for batch in range(batches):
            synthetic, synthetic_events = build_synthetic_panel(
                parameters,
                scenario,
                seed=seed + 1009 * scenario_index + 97 * batch,
            )
            estimates, weekly, _ = infer(
                synthetic,
                synthetic_events,
                **parameters,
                draws=draws,
                seed=seed + 5000 + 1009 * scenario_index + 97 * batch,
                keep_samples=False,
            )
            keys = ["contestant_id", "season", "week"]
            detail = estimates.merge(
                synthetic[keys + ["true_fan_share"]], on=keys, validate="one_to_one"
            )
            detail["batch"] = batch
            detail["scenario"] = scenario
            weekly["batch"] = batch
            weekly["scenario"] = scenario
            details.append(detail)
            weekly_outputs.append(weekly)
    detail = pd.concat(details, ignore_index=True)
    weekly = pd.concat(weekly_outputs, ignore_index=True)
    return _summary(detail, weekly), detail, weekly
