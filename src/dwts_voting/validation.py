"""Rolling pre-update evaluation and development-season tuning."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .contexts import EventContext, prepare_contexts
from .filter import infer


def historical_consistency(weekly: pd.DataFrame) -> dict:
    """Compatibility of the representatives under the registered event models."""
    included = weekly[weekly.in_validation]
    return {
        "n_events": int(len(included)),
        "n_consistent": int(included.back_substitution_ok.eq(1).sum()),
        "consistency_rate": float(included.back_substitution_ok.mean()),
        "by_kind": included.groupby("kind").back_substitution_ok.mean().to_dict(),
        "by_mode": included.groupby("mode").back_substitution_ok.mean().to_dict(),
    }


def _mean_nll(probabilities: pd.Series) -> float:
    """Mean negative log likelihood with a probability floor."""
    return float(-np.log(probabilities.clip(lower=1e-12)).mean())


def _metric_row(
    events: pd.DataFrame, period: str, method: str, scope: str
) -> dict:
    """One validation row with targets and probabilities for an event scope."""
    finale = scope == "finale"
    return dict(
        period=period,
        method=method,
        event_scope=scope,
        n_events=len(events),
        hit_target="winner" if finale else "elimination_set",
        nll_target="full_final_order" if finale else "elimination_set",
        model_hit_rate=(
            events.winner_hit.mean() if finale else events.pred_hit.mean()
        ),
        judge_only_hit_rate=events.baseline_judge_hit.mean(),
        random_hit_rate=events.baseline_random_hit.mean(),
        model_nll=events.pred_nll.mean(),
        judge_only_nll=_mean_nll(events.baseline_judge_probability),
        random_nll=_mean_nll(events.baseline_random_probability),
        model_winner_nll=events.winner_nll.mean() if finale else np.nan,
        judge_only_winner_nll=(
            _mean_nll(events.baseline_judge_winner_probability) if finale else np.nan
        ),
        random_winner_nll=(
            _mean_nll(events.baseline_random_winner_probability) if finale else np.nan
        ),
        n_danger_events=int(events.danger_coverage.notna().sum()),
        danger_coverage=events.danger_coverage.mean(),
        back_substitution_ok=events.back_substitution_ok.mean(),
    )


def validation_tables(weekly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report separate targets and denominators for each event type."""
    rows = []
    validated = weekly[weekly.in_validation]
    periods = {
        "train_seasons_1_21": validated.season <= 21,
        "holdout_seasons_22_34": validated.season >= 22,
        "all_seasons": pd.Series(True, index=validated.index),
    }
    for period, mask in periods.items():
        for method in ["all", "rank", "percentage"]:
            subset = validated[mask]
            if method != "all":
                subset = subset[subset.method.eq(method)]
            elim = subset[subset.kind.eq("elimination")]
            direct = elim["mode"].eq("direct")
            scopes = {
                "elimination": elim,
                "direct_single": elim[direct & elim.k_eliminated.eq(1)],
                "direct_multi": elim[direct & elim.k_eliminated.gt(1)],
                "judge_save": elim[elim["mode"].eq("save")],
                "mixed_double": elim[elim["mode"].eq("mixed")],
                "finale": subset[
                    subset.kind.isin(["finale", "finale_staged"])
                ],
            }
            rows.extend(
                _metric_row(events, period, method, scope)
                for scope, events in scopes.items()
                if len(events)
            )
    danger = validated[validated.danger_coverage.notna()]
    finale_summary = pd.DataFrame([
        dict(
            n_finale_events=int(
                validated.kind.isin(["finale", "finale_staged"]).sum()
            ),
            n_save_events=len(danger),
            mean_danger_coverage=danger.danger_coverage.mean(),
        )
    ])
    return pd.DataFrame(rows), finale_summary


def _tune_configuration(
    candidate: tuple[float, float, float],
    contexts: list[EventContext] | None,
    draws: int,
    seeds: tuple[int, ...],
) -> dict:
    """Mean pre-update metrics across paired seeds for one configuration."""
    beta, rho, kappa = candidate
    replicates = []
    for seed in seeds:
        _, weekly, _ = infer(
            pd.DataFrame(),
            pd.DataFrame(),
            beta=beta,
            rho=rho,
            kappa=kappa,
            draws=draws,
            seed=seed,
            keep_samples=False,
            seasons=(1, 21),
            contexts=contexts,
            keep_estimates=False,
        )
        train = weekly[weekly.in_validation]
        elim = train[train.kind.eq("elimination")]
        replicates.append(
            dict(
                seed=seed,
                train_nll=train.pred_nll.mean(),
                train_hit_rate=train.pred_hit.mean(),
                train_elimination_nll=elim.pred_nll.mean(),
                train_danger_coverage=elim.danger_coverage.mean(),
                train_back_substitution_ok=train.back_substitution_ok.mean(),
                mean_ess_fraction=train.ess_fraction.mean(),
            )
        )
    replicate_table = pd.DataFrame(replicates).set_index("seed")
    series = replicate_table.train_nll
    return dict(
        beta=beta,
        rho=rho,
        kappa=kappa,
        **replicate_table.mean().to_dict(),
        train_nll_sd=series.std(ddof=1) if len(seeds) > 1 else 0.0,
        train_nll_min=series.min(),
        train_nll_max=series.max(),
        n_seeds=len(seeds),
        **{
            f"train_nll_seed_{rep_seed}": value
            for rep_seed, value in series.items()
        },
    )


def tune_hyperparameters(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    draws: int = 4000,
    seeds: tuple[int, ...] = (202600, 202697, 202794),
    workers: int = 1,
) -> tuple[pd.DataFrame, dict]:
    """Search a paired grid with the same seeds and a fixed development cohort."""
    if not seeds or workers < 1:
        raise ValueError("At least one tuning seed and worker are required")
    contexts = prepare_contexts(panel, events) if len(events) else None
    candidates = list(
        product((0.0, 0.6, 1.2), (0.0, 0.5, 0.9), (25.0, 50.0, 100.0))
    )
    task = partial(
        _tune_configuration, contexts=contexts, draws=draws, seeds=seeds
    )
    if workers == 1:
        rows = list(map(task, candidates))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            rows = list(pool.map(task, candidates))
    tuning = pd.DataFrame(rows).sort_values(
        ["train_nll", "train_hit_rate"], ascending=[True, False]
    ).reset_index(drop=True)
    best = tuning.iloc[0]
    selected = {key: float(best[key]) for key in ("beta", "rho", "kappa")}
    return tuning, selected


def ablation_table(
    tuning: pd.DataFrame, selected: dict[str, float]
) -> pd.DataFrame:
    """Compare complete and ablated priors without using holdout for selection."""
    definitions = {
        "selected": (selected["beta"], selected["rho"], selected["kappa"]),
        "no_judge_signal": (0.0, selected["rho"], selected["kappa"]),
        "no_temporal_persistence": (selected["beta"], 0.0, selected["kappa"]),
        "uniform_prior": (0.0, 0.0, selected["kappa"]),
        "strong_judge_prior": (1.2, 0.0, selected["kappa"]),
    }
    rows = []
    for label, values in definitions.items():
        match = tuning[
            tuning.beta.eq(values[0])
            & tuning.rho.eq(values[1])
            & tuning.kappa.eq(values[2])
        ]
        if not len(match):
            continue
        row = match.iloc[0].to_dict()
        row["configuration"] = label
        rows.append(row)
    columns = [
        "configuration",
        "beta",
        "rho",
        "kappa",
        "train_nll",
        "train_nll_sd",
        "n_seeds",
        "train_hit_rate",
        "train_danger_coverage",
        "train_back_substitution_ok",
    ]
    return pd.DataFrame(rows, columns=columns)
