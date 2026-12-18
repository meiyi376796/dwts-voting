"""Parameter-configuration and particle-ESS sensitivity analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .counterfactual import compare_rules
from .filter import infer
from .policy import policy_analysis
from .serialization import json_safe
from .validation import validation_tables

PARAMETER_COLUMNS = ["beta", "rho", "kappa"]
ESTIMATE_KEYS = ["season", "week", "contestant_id"]


def _tag(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Prefix rows with the configuration id and its parameters."""
    tagged = frame.copy()
    tagged.insert(0, "config_id", config["config_id"])
    for key in PARAMETER_COLUMNS:
        tagged[key] = config[key]
    return tagged


def top_configurations(tuning: pd.DataFrame, n_configs: int = 3) -> list[dict]:
    """Return the best distinct parameter configurations by mean tuning NLL."""
    if n_configs < 1:
        raise ValueError("n_configs must be positive")
    missing = set(PARAMETER_COLUMNS + ["train_nll"]).difference(tuning.columns)
    if missing:
        raise ValueError(f"Tuning table is missing columns: {sorted(missing)}")
    ordered = tuning.sort_values(
        ["train_nll", "train_hit_rate"], ascending=[True, False]
    ).drop_duplicates(PARAMETER_COLUMNS)
    configurations = []
    for rank, row in enumerate(ordered.head(n_configs).itertuples(), start=1):
        configurations.append(
            {
                "config_id": f"rank_{rank}",
                **{key: float(getattr(row, key)) for key in PARAMETER_COLUMNS},
            }
        )
    return configurations


def validation_sensitivity(weekly: pd.DataFrame) -> pd.DataFrame:
    """Validate on all events and on only events meeting their ESS target."""
    frames = []
    for scope in ("all_events", "ess_target_met"):
        subset = weekly
        if scope == "ess_target_met":
            # Keep descriptive rows; validation_tables applies its own filter.
            subset = weekly[
                ~weekly.in_validation | weekly.ess_target_met.eq(True)
            ]
        table, _ = validation_tables(subset)
        table["evaluation_scope"] = scope
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def compare_estimates(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    reference_id: str,
    candidate_id: str,
) -> dict:
    """Summarise fan-share and interval changes between two configurations."""
    columns = ESTIMATE_KEYS + ["fan_share", "interval_width90"]
    merged = reference[columns].merge(
        candidate[columns],
        on=ESTIMATE_KEYS,
        how="inner",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    if not len(merged):
        raise ValueError("Estimate tables have no shared contestant-week rows")
    difference = merged.fan_share_candidate - merged.fan_share_reference
    absolute = difference.abs()
    correlations = []
    for _, block in merged.groupby(["season", "week"], sort=False):
        if (
            block.fan_share_reference.nunique() < 2
            or block.fan_share_candidate.nunique() < 2
        ):
            continue
        correlation = spearmanr(
            block.fan_share_reference, block.fan_share_candidate
        ).statistic
        if np.isfinite(correlation):
            correlations.append(correlation)
    return {
        "reference_config": reference_id,
        "candidate_config": candidate_id,
        "n_contestant_weeks": int(len(merged)),
        "mean_abs_share_diff_pp": float(100 * absolute.mean()),
        "median_abs_share_diff_pp": float(100 * absolute.median()),
        "p95_abs_share_diff_pp": float(100 * absolute.quantile(0.95)),
        "max_abs_share_diff_pp": float(100 * absolute.max()),
        "mean_weekly_spearman": (
            float(np.mean(correlations)) if correlations else np.nan
        ),
        "mean_interval_width_diff_pp": float(
            100
            * (
                merged.interval_width90_candidate
                - merged.interval_width90_reference
            ).mean()
        ),
    }


def _summarise_policies(policy_selection: dict) -> dict:
    """Condense per-configuration policy results for the summary."""
    summary = {}
    for config_id, regimes in policy_selection.items():
        summary[config_id] = {}
        for regime, result in regimes["regimes"].items():
            summary[config_id][regime] = {
                "nu_star_2pp": result["selections"][0.02]["nu_star"],
                "adopt": result["holdout"]["adopt"],
                "delta_alignment_judge": result["holdout"][
                    "delta_alignment_judge"
                ],
                "delta_alignment_judge_ci": result["holdout"][
                    "delta_alignment_judge_ci"
                ],
                "delta_alignment_fan": result["holdout"][
                    "delta_alignment_fan"
                ],
                "delta_phi_mean": result["holdout"]["delta_phi_mean"],
            }
    return summary


def run_sensitivity(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    tuning: pd.DataFrame,
    output_dir: str | Path,
    n_configs: int = 3,
    draws: int = 20000,
    keep_samples: int = 2000,
    seed: int = 202602,
) -> dict:
    """Run top-parameter and ESS sensitivity analyses without retuning."""
    configurations = top_configurations(tuning, n_configs)
    if not configurations:
        raise ValueError("No parameter configurations are available")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    estimate_frames = []
    weekly_frames = []
    validation_frames = []
    rule_frames = []
    policy_grids = []
    comparisons = []
    configuration_summary = []
    policy_selection = {}
    reference_estimates = None
    reference_id = configurations[0]["config_id"]

    for config in configurations:
        config_id = config["config_id"]
        parameters = {key: config[key] for key in PARAMETER_COLUMNS}
        print(f"== sensitivity {config_id}: {parameters} ==", flush=True)
        estimates, weekly, samples = infer(
            panel,
            events,
            **parameters,
            draws=draws,
            seed=seed,
            keep_prior=keep_samples,
            keep_posterior=keep_samples,
            keep_samples=True,
            verbose=True,
        )
        if reference_estimates is None:
            reference_estimates = estimates
        else:
            comparisons.append(
                compare_estimates(
                    reference_estimates, estimates, reference_id, config_id
                )
            )
        estimate_frames.append(_tag(estimates, config))
        weekly_frames.append(_tag(weekly, config))
        validation_frames.append(_tag(validation_sensitivity(weekly), config))

        regime_rules = []
        regime_policies = {}
        for regime in ("prior_predictive", "posterior"):
            _, _, rule_summary = compare_rules(samples, regime)
            rule_summary["regime"] = regime
            regime_rules.append(rule_summary)
            policy = policy_analysis(
                samples, regime,
                locked_selections=regime_policies["prior_predictive"]["selections"]
                if regime == "posterior" else None,
            )
            regime_policies[regime] = policy
            policy_grids.append(
                _tag(policy["scope_table"].assign(regime=regime), config)
            )
        rule_frames.append(
            _tag(pd.concat(regime_rules, ignore_index=True), config)
        )
        policy_selection[config_id] = {
            "parameters": parameters,
            "regimes": {
                regime: {
                    "selections": result["selections"],
                    "holdout": result["holdout"],
                }
                for regime, result in regime_policies.items()
            },
        }
        validated = weekly[weekly.in_validation]
        configuration_summary.append(
            {
                "config_id": config_id,
                **parameters,
                "n_low_ess_events": int(validated.ess_target_met.eq(False).sum()),
                "n_prior_fallback_events": int(
                    weekly.estimate_status.eq(
                        "prior_fallback_no_compatible_draw"
                    ).sum()
                ),
                "mean_ess_fraction": float(validated.ess_fraction.mean()),
                "min_ess_fraction": float(validated.ess_fraction.min()),
                "max_proposals": int(weekly.n_proposals.max()),
            }
        )

    estimates = pd.concat(estimate_frames, ignore_index=True)
    weekly = pd.concat(weekly_frames, ignore_index=True)
    validation = pd.concat(validation_frames, ignore_index=True)
    rules = pd.concat(rule_frames, ignore_index=True)
    policy_grid = pd.concat(policy_grids, ignore_index=True)
    comparison_table = pd.DataFrame(comparisons)
    for name, frame in {
        "fan_vote_estimates.csv": estimates,
        "weekly_diagnostics.csv": weekly,
        "validation_metrics.csv": validation,
        "rule_summary.csv": rules,
        "policy_grid.csv": policy_grid,
        "estimate_comparisons.csv": comparison_table,
    }.items():
        frame.to_csv(output_dir / name, index=False, encoding="utf-8-sig")

    holdout = validation[
        validation.period.eq("holdout_seasons_22_34")
        & validation.method.eq("all")
    ]
    summary = {
        "status": "success",
        "reference_config": reference_id,
        "common_inference_seed": seed,
        "draws_per_batch": draws,
        "particles_retained": keep_samples,
        "configurations": configuration_summary,
        "validation_holdout": holdout.to_dict("records"),
        "estimate_comparisons": comparisons,
        "policy": _summarise_policies(policy_selection),
        "scope_note": (
            "Sensitivity covers inference, outcome validation, fan shares, "
            "paired rule comparisons and policy selection. ESS-restricted "
            "validation is a diagnostic subset, not a new model fit."
        ),
    }
    (output_dir / "policy_selection.json").write_text(
        json.dumps(json_safe(policy_selection), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    return summary
