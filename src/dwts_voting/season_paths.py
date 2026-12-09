"""Whole-season joint vote-share paths via backward sampling."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from .contexts import WeekSamples
from .filter import EPS, centred_log, map_parent


def _transition_log_density_matrix(
    children: np.ndarray,
    parents: np.ndarray,
    judge_share: np.ndarray,
    beta: float,
    rho: float,
    kappa: float,
) -> np.ndarray:
    """log f_theta(child_a | parent_b) for all pairs."""
    log_judge = centred_log(judge_share)
    logits = beta * log_judge[None, :] + rho * centred_log(parents)
    logits -= logits.max(axis=1, keepdims=True)
    centre = np.exp(logits)
    centre /= centre.sum(axis=1, keepdims=True)
    alpha = kappa * centre  # (B, n)
    log_norm = gammaln(kappa) - gammaln(alpha).sum(axis=1)  # (B,)
    log_children = np.log(np.maximum(children, EPS))  # (P, n)
    return log_norm[None, :] + log_children @ (alpha - 1.0).T


def season_backward_paths(
    samples: dict[tuple[int, int], WeekSamples],
    season: int,
    n_paths: int,
    beta: float,
    rho: float,
    kappa: float,
    seed: int,
) -> dict[int, np.ndarray]:
    """Sample joint paths for one season."""
    rng = np.random.default_rng(seed)
    weeks = sorted(week for (s, week) in samples if s == season)
    if not weeks:
        return {}
    posterior = {week: samples[(season, week)].posterior for week in weeks}
    ids = {week: samples[(season, week)].contestant_ids for week in weeks}
    judges = {week: samples[(season, week)].judge_share for week in weeks}
    paths: dict[int, np.ndarray] = {}
    terminal = weeks[-1]
    terminal_index = rng.integers(0, len(posterior[terminal]), size=n_paths)
    chosen = {terminal: terminal_index}
    for position in range(len(weeks) - 2, -1, -1):
        week, child_week = weeks[position], weeks[position + 1]
        parents = posterior[week]
        aligned = map_parent(
            ids[week], parents, ids[child_week], 1.0 / len(ids[child_week])
        )
        children = posterior[child_week][chosen[child_week]]  # (P, n_child)
        log_density = _transition_log_density_matrix(
            children, aligned, judges[child_week], beta, rho, kappa
        )
        log_density -= log_density.max(axis=1, keepdims=True)
        weights = np.exp(log_density)
        weights /= weights.sum(axis=1, keepdims=True)
        cumulative = np.cumsum(weights, axis=1)
        uniforms = rng.random((n_paths, 1))
        chosen[week] = (cumulative < uniforms).sum(axis=1).clip(
            0, len(parents) - 1
        )
    for week in weeks:
        paths[week] = posterior[week][chosen[week]]
    return paths


def all_season_paths(
    samples: dict[tuple[int, int], WeekSamples],
    n_paths: int,
    beta: float,
    rho: float,
    kappa: float,
    seed: int = 202630,
) -> dict[tuple[int, int], np.ndarray]:
    """Backward-sample every season; keys are (season, week)."""
    seasons = sorted({season for season, _ in samples})
    paths: dict[tuple[int, int], np.ndarray] = {}
    for season in seasons:
        season_paths = season_backward_paths(
            samples, season, n_paths, beta, rho, kappa, seed + season
        )
        for week, array in season_paths.items():
            paths[(season, week)] = array
    return paths
