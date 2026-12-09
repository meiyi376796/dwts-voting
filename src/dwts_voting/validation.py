"""Rolling validation, tuning and ablation summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .filter import infer


def historical_consistency(weekly: pd.DataFrame) -> dict:
    """Share of included events reproduced by the representative particle."""
    included = weekly[weekly.in_validation]
    return {
        "n_events": int(len(included)),
        "n_consistent": int(included.back_substitution_ok.sum()),
        "consistency_rate": float(included.back_substitution_ok.mean()),
        "by_kind": included.groupby("kind").back_substitution_ok.mean().to_dict(),
    }


def validation_tables(weekly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build rolling pre-update validation tables split by development/holdout."""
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
            if len(elim):
                rows.append(
                    {
                        "period": period,
                        "method": method,
                        "event_scope": "elimination",
                        "n_events": len(elim),
                        "model_hit_rate": elim.pred_hit.mean(),
                        "judge_only_hit_rate": elim.baseline_judge_hit.mean(),
                        "random_hit_rate": elim.baseline_random_hit.mean(),
                        "model_nll": elim.pred_nll.mean(),
                        "judge_only_nll": -np.log(
                            elim.baseline_judge_probability.clip(lower=1e-12)
                        ).mean(),
                        "random_nll": -np.log(
                            elim.baseline_random_probability.clip(lower=1e-12)
                        ).mean(),
                        "danger_coverage": elim.danger_coverage.mean(),
                        "back_substitution_ok": elim.back_substitution_ok.mean(),
                    }
                )
            fin = subset[subset.kind.isin(["finale", "finale_staged"])]
            if len(fin):
                rows.append(
                    {
                        "period": period,
                        "method": method,
                        "event_scope": "finale",
                        "n_events": len(fin),
                        "model_hit_rate": fin.winner_hit.mean(),
                        "judge_only_hit_rate": fin.baseline_judge_hit.mean(),
                        "random_hit_rate": fin.baseline_random_hit.mean(),
                        "model_nll": fin.pred_nll.mean(),
                        "judge_only_nll": -np.log(
                            fin.baseline_judge_probability.clip(lower=1e-12)
                        ).mean(),
                        "random_nll": -np.log(
                            fin.baseline_random_probability.clip(lower=1e-12)
                        ).mean(),
                        "danger_coverage": np.nan,
                        "back_substitution_ok": fin.back_substitution_ok.mean(),
                    }
                )
    danger = validated[validated.danger_coverage.notna()]
    finale_summary = pd.DataFrame(
        [
            {
                "n_finale_events": int(
                    validated.kind.isin(["finale", "finale_staged"]).sum()
                ),
                "n_save_events": len(danger),
                "mean_danger_coverage": danger.danger_coverage.mean(),
            }
        ]
    )
    return pd.DataFrame(rows), finale_summary


def tune_hyperparameters(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    draws: int = 4000,
    seeds: tuple[int, ...] = (202600, 202697, 202794),
) -> tuple[pd.DataFrame, dict]:
    """Run a paired multi-seed grid search on development-season pre-update NLL."""
    if not seeds:
        raise ValueError("At least one tuning seed is required")
    candidates = [
        (beta, rho, kappa)
        for beta in (0.0, 0.6, 1.2)
        for rho in (0.0, 0.5, 0.9)
        for kappa in (25.0, 50.0, 100.0)
    ]
    rows = []
    metric_names = [
        "train_nll",
        "train_hit_rate",
        "train_elimination_nll",
        "train_danger_coverage",
        "train_back_substitution_ok",
        "mean_ess_fraction",
    ]
    for beta, rho, kappa in candidates:
        print(
            f"Tuning beta={beta}, rho={rho}, kappa={kappa}, seeds={seeds}",
            flush=True,
        )
        replicates = []
        # The same seeds are used for every candidate to pair Monte Carlo noise.
        for seed in seeds:
            _, weekly, _ = infer(
                panel,
                events,
                beta=beta,
                rho=rho,
                kappa=kappa,
                draws=draws,
                seed=seed,
                keep_samples=False,
                seasons=(1, 21),
            )
            train = weekly[weekly.in_validation]
            elim = train[train.kind.eq("elimination")]
            replicates.append(
                {
                    "seed": seed,
                    "train_nll": train.pred_nll.mean(),
                    "train_hit_rate": train.pred_hit.mean(),
                    "train_elimination_nll": elim.pred_nll.mean(),
                    "train_danger_coverage": elim.danger_coverage.mean(),
                    "train_back_substitution_ok": train.back_substitution_ok.mean(),
                    "mean_ess_fraction": train.ess_fraction.mean(),
                }
            )
        replicate_table = pd.DataFrame(replicates)
        row = {"beta": beta, "rho": rho, "kappa": kappa}
        for metric in metric_names:
            row[metric] = replicate_table[metric].mean()
        row["train_nll_sd"] = (
            replicate_table.train_nll.std(ddof=1) if len(seeds) > 1 else 0.0
        )
        row["train_nll_min"] = replicate_table.train_nll.min()
        row["train_nll_max"] = replicate_table.train_nll.max()
        row["n_seeds"] = len(seeds)
        for replicate in replicates:
            row[f"train_nll_seed_{replicate['seed']}"] = replicate["train_nll"]
        rows.append(row)
    tuning = pd.DataFrame(rows).sort_values(
        ["train_nll", "train_hit_rate"], ascending=[True, False]
    ).reset_index(drop=True)
    best = tuning.iloc[0]
    selected = {key: float(best[key]) for key in ["beta", "rho", "kappa"]}
    return tuning, selected


def ablation_table(tuning: pd.DataFrame, selected: dict[str, float]) -> pd.DataFrame:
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
    return pd.DataFrame(rows)[columns]
