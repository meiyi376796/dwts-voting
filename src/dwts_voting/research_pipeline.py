"""End-to-end research pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .calibration import simulate_calibration
from .counterfactual import (
    alignment_metrics,
    compare_rules,
    controversial_cases,
    finale_rule_comparison,
    perturbation_flips,
)
from .factors import build_factor_frame, channel_comparison, placement_model
from .feasibility import feasibility_table
from .filter import infer
from .paths import OUTPUTS, PROCESSED_DATA
from .pipeline import run_pipeline
from .policy import policy_analysis
from .season_paths import all_season_paths
from .serialization import json_safe
from .validation import (
    ablation_table,
    historical_consistency,
    tune_hyperparameters,
    validation_tables,
)

INFERENCE_SEED = 202602


@dataclass(frozen=True)
class InferenceOutputs:
    """Products of tuning, filtering, validation and simulation calibration."""

    selected: dict
    estimates: pd.DataFrame
    weekly: pd.DataFrame
    samples: dict
    validation: pd.DataFrame
    consistency: dict
    calibration: pd.DataFrame


@dataclass(frozen=True)
class RuleOutputs:
    """Paired rule comparisons and channel-alignment summaries."""

    rule_outputs: dict
    alignment_summary: pd.DataFrame


@dataclass(frozen=True)
class FactorOutputs:
    """Two-channel association and final-placement model tables."""

    channel_table: pd.DataFrame
    placement: pd.DataFrame


@dataclass(frozen=True)
class PolicyOutputs:
    """Development and holdout results for vote-gap compression policies."""

    results: dict


def _prepare_directories(output_dir: Path) -> tuple[Path, Path]:
    """Create the model and analysis output directories."""
    model_dir = output_dir / "models"
    analysis_dir = output_dir / "analysis"
    for directory in [model_dir, analysis_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    return model_dir, analysis_dir


def _run_inference_stage(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    model_dir: Path,
    tuning_draws: int,
    final_draws: int,
    keep_samples: int,
    calibration_batches: int,
    calibration_draws: int,
) -> InferenceOutputs:
    """Tune, filter, validate and calibrate; write the model outputs."""
    print("== tuning on development seasons 1-21 ==", flush=True)
    tuning, selected = tune_hyperparameters(panel, events, draws=tuning_draws)
    print(f"Selected parameters: {selected}", flush=True)
    estimates, weekly, samples = infer(
        panel,
        events,
        **selected,
        draws=final_draws,
        seed=INFERENCE_SEED,
        keep_prior=keep_samples,
        keep_posterior=keep_samples,
        keep_samples=True,
        verbose=True,
    )
    static = panel[
        [
            "contestant_id",
            "season",
            "week",
            "ballroom_partner",
            "industry",
            "age",
            "placement",
            "results",
            "is_withdrew",
            "is_finalist",
        ]
    ]
    estimates = estimates.merge(
        static,
        on=["contestant_id", "season", "week"],
        how="left",
        validate="one_to_one",
    )
    estimates["evidence_level"] = "event_conditioned_inversion_not_prediction"
    estimates.to_csv(
        model_dir / "fan_vote_estimates.csv", index=False, encoding="utf-8-sig"
    )
    weekly.to_csv(
        model_dir / "weekly_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    tuning.to_csv(
        model_dir / "hyperparameter_tuning.csv", index=False, encoding="utf-8-sig"
    )
    ablation_table(tuning, selected).to_csv(
        model_dir / "ablation_metrics.csv", index=False, encoding="utf-8-sig"
    )
    validation, finale_validation = validation_tables(weekly)
    validation["evidence_level"] = "rolling_outcome_validation_not_vote_accuracy"
    validation.to_csv(
        model_dir / "validation_metrics.csv", index=False, encoding="utf-8-sig"
    )
    finale_validation.to_csv(
        model_dir / "finale_validation.csv", index=False, encoding="utf-8-sig"
    )
    consistency = historical_consistency(weekly)
    (model_dir / "historical_consistency.json").write_text(
        json.dumps(json_safe(consistency), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("== structural feasibility ranges ==", flush=True)
    feasibility = feasibility_table(panel, events)
    feasibility["evidence_level"] = "rule_implied_bounds_not_estimates"
    feasibility.to_csv(
        model_dir / "feasibility_bounds.csv", index=False, encoding="utf-8-sig"
    )

    if calibration_batches > 0:
        print("== synthetic recovery calibration ==", flush=True)
        calibration, calibration_detail, calibration_weekly = simulate_calibration(
            selected, batches=calibration_batches, draws=calibration_draws
        )
        calibration.to_csv(
            model_dir / "simulation_calibration.csv",
            index=False,
            encoding="utf-8-sig",
        )
        calibration_detail.to_csv(
            model_dir / "simulation_calibration_estimates.csv",
            index=False,
            encoding="utf-8-sig",
        )
        calibration_weekly.to_csv(
            model_dir / "simulation_calibration_diagnostics.csv",
            index=False,
            encoding="utf-8-sig",
        )
    else:
        calibration = pd.DataFrame()
    return InferenceOutputs(
        selected=selected,
        estimates=estimates,
        weekly=weekly,
        samples=samples,
        validation=validation,
        consistency=consistency,
        calibration=calibration,
    )


def _run_rule_stage(
    samples: dict,
    estimates: pd.DataFrame,
    analysis_dir: Path,
) -> RuleOutputs:
    """Run paired rule comparisons, case analyses and alignment metrics."""
    print("== paired four-rule comparison ==", flush=True)
    rule_outputs = {}
    for regime in ["prior_predictive", "posterior"]:
        rule_weekly, rule_season, rule_summary = compare_rules(samples, regime)
        rule_weekly["regime"] = regime
        rule_season["regime"] = regime
        rule_summary["regime"] = regime
        rule_outputs[regime] = (rule_weekly, rule_season, rule_summary)
    pd.concat([v[0] for v in rule_outputs.values()]).to_csv(
        analysis_dir / "rule_weekly_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat([v[1] for v in rule_outputs.values()]).to_csv(
        analysis_dir / "rule_season_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat([v[2] for v in rule_outputs.values()]).to_csv(
        analysis_dir / "rule_summary.csv", index=False, encoding="utf-8-sig"
    )
    alignment_weekly, alignment_summary = alignment_metrics(
        samples, "prior_predictive"
    )
    alignment_weekly.to_csv(
        analysis_dir / "alignment_weekly.csv", index=False, encoding="utf-8-sig"
    )
    alignment_summary.to_csv(
        analysis_dir / "alignment_summary.csv", index=False, encoding="utf-8-sig"
    )
    flip_frames = []
    for delta in (0.005, 0.01, 0.02):
        flip_weekly, flip_summary = perturbation_flips(
            samples, "prior_predictive", delta=delta
        )
        flip_weekly["delta"] = delta
        flip_summary["delta"] = delta
        flip_frames.append((flip_weekly, flip_summary))
    pd.concat([f[0] for f in flip_frames]).to_csv(
        analysis_dir / "perturbation_weekly.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat([f[1] for f in flip_frames]).to_csv(
        analysis_dir / "perturbation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cases, case_weekly = controversial_cases(samples, estimates)
    cases["evidence_level"] = "model_based_counterfactual"
    cases.to_csv(
        analysis_dir / "controversial_cases.csv", index=False, encoding="utf-8-sig"
    )
    case_weekly.to_csv(
        analysis_dir / "controversial_weekly.csv",
        index=False,
        encoding="utf-8-sig",
    )
    finales = finale_rule_comparison(samples)
    finales.to_csv(
        analysis_dir / "finale_rule_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return RuleOutputs(
        rule_outputs=rule_outputs,
        alignment_summary=alignment_summary,
    )


def _run_factor_stage(
    panel: pd.DataFrame,
    contestants: pd.DataFrame,
    samples: dict,
    selected: dict,
    analysis_dir: Path,
    n_paths: int,
    factor_bootstrap: int,
    placement_bootstrap: int,
) -> FactorOutputs:
    """Fit the two-channel mixed models and the placement model."""
    print("== season paths and two-channel mixed models ==", flush=True)
    paths = all_season_paths(
        samples,
        n_paths=n_paths,
        beta=selected["beta"],
        rho=selected["rho"],
        kappa=selected["kappa"],
    )
    frame = build_factor_frame(
        panel, contestants, paths, samples, n_paths_used=min(10, n_paths)
    )
    channel_table, variance_table = channel_comparison(
        frame, n_bootstrap=factor_bootstrap
    )
    channel_table["evidence_level"] = "conditional_association_not_causal"
    channel_table.to_csv(
        analysis_dir / "factor_channel_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )
    variance_table.to_csv(
        analysis_dir / "factor_variance_components.csv",
        index=False,
        encoding="utf-8-sig",
    )
    sensitivity_rows = []
    for label, kwargs in {
        "exclude_relay_week": {"exclude_relay_week": True},
        "exclude_allstar_season_15": {"exclude_seasons": (15,)},
    }.items():
        variant = build_factor_frame(
            panel,
            contestants,
            paths,
            samples,
            n_paths_used=2,
            **kwargs,
        )
        fan_fit = channel_comparison(variant, n_bootstrap=0)[0]
        fan_fit["variant"] = label
        sensitivity_rows.append(fan_fit)
    pd.concat(sensitivity_rows).to_csv(
        analysis_dir / "factor_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    placement = placement_model(
        contestants, n_bootstrap=placement_bootstrap
    )
    placement["evidence_level"] = "recorded_placements_association"
    placement.to_csv(
        analysis_dir / "placement_model.csv", index=False, encoding="utf-8-sig"
    )
    return FactorOutputs(channel_table=channel_table, placement=placement)


def _run_policy_stage(samples: dict, analysis_dir: Path) -> PolicyOutputs:
    """Evaluate the vote-gap compression policy on both regimes."""
    print("== vote-gap compression policy ==", flush=True)
    policy_results = {}
    for regime in ["prior_predictive", "posterior"]:
        policy_results[regime] = policy_analysis(samples, regime)
    scope_table = pd.concat(
        [
            result["scope_table"].assign(regime=regime)
            for regime, result in policy_results.items()
        ],
        ignore_index=True,
    )
    scope_table.to_csv(
        analysis_dir / "policy_grid.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(
        [
            result["season_table"].assign(regime=regime)
            for regime, result in policy_results.items()
        ],
        ignore_index=True,
    ).to_csv(
        analysis_dir / "policy_season_table.csv",
        index=False,
        encoding="utf-8-sig",
    )
    policy_selection = {
        regime: {
            "selections": {
                str(tol): result["selections"][tol]
                for tol in result["selections"]
            },
            "holdout": result["holdout"],
        }
        for regime, result in policy_results.items()
    }
    (analysis_dir / "policy_selection.json").write_text(
        json.dumps(json_safe(policy_selection), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return PolicyOutputs(results=policy_results)


def _build_summary(
    panel: pd.DataFrame,
    inference: InferenceOutputs,
    rules: RuleOutputs,
    factors: FactorOutputs,
    policy: PolicyOutputs,
    final_draws: int,
    keep_samples: int,
) -> dict:
    """Assemble the machine-readable research summary."""
    validation = inference.validation
    holdout_row = validation[
        validation.period.eq("holdout_seasons_22_34")
        & validation.method.eq("all")
        & validation.event_scope.eq("elimination")
    ]
    policy_results = policy.results
    return {
        "status": "success",
        "coverage": {
            "seasons": int(panel.season.nunique()),
            "settlement_events": int(len(inference.weekly)),
            "validated_events": int(inference.weekly.in_validation.sum()),
            "descriptive_only_events": int(
                (
                    ~inference.weekly.in_validation
                    & inference.weekly.kind.ne("none")
                ).sum()
            ),
            "active_contestant_weeks": int(len(inference.estimates)),
        },
        "model": {
            "family": (
                "sequential Dirichlet particle filter with probabilistic "
                "event likelihoods"
            ),
            "selected_parameters": inference.selected,
            "pre_update_proposals_per_event": final_draws,
            "particles_retained_per_event": keep_samples,
            "random_seed": INFERENCE_SEED,
            "gamma_save": 0.0,
            "absolute_vote_scale": (
                "not identifiable; 10000 is a normalised index"
            ),
        },
        "validation_holdout_elimination": (
            holdout_row.iloc[0].to_dict() if len(holdout_row) else {}
        ),
        "historical_consistency": inference.consistency,
        "uncertainty": {
            "mean_90_interval_width_pp": float(
                inference.estimates.interval_width90.mean() * 100
            ),
            "median_90_interval_width_pp": float(
                inference.estimates.interval_width90.median() * 100
            ),
            "mean_ess_fraction": float(
                inference.weekly.loc[
                    inference.weekly.in_validation, "ess_fraction"
                ].mean()
            ),
            "min_ess_fraction": float(
                inference.weekly.loc[
                    inference.weekly.in_validation, "ess_fraction"
                ].min()
            ),
            "n_low_ess_events": int(
                (
                    inference.weekly.in_validation
                    & inference.weekly.ess_target_met.eq(False)
                ).sum()
            ),
            "n_prior_fallback_events": int(
                inference.weekly.estimate_status.eq(
                    "prior_fallback_no_compatible_draw"
                ).sum()
            ),
        },
        "synthetic_calibration": inference.calibration.to_dict("records"),
        "rule_comparison": {
            regime: rules.rule_outputs[regime][2].to_dict("records")
            for regime in rules.rule_outputs
        },
        "alignment": rules.alignment_summary.to_dict("records"),
        "policy": {
            regime: {
                "nu_star_2pp": policy_results[regime]["selections"][0.02][
                    "nu_star"
                ],
                "holdout": policy_results[regime]["holdout"],
            }
            for regime in policy_results
        },
        "factors": factors.channel_table.to_dict("records"),
        "placement_model": factors.placement.to_dict("records"),
        "evidence_contract": {
            "observed_data": (
                "Observed scores and results are facts; inferred votes are not."
            ),
            "temporal_outcome_validation": (
                "Pre-update metrics evaluate elimination outcomes only, "
                "not vote accuracy."
            ),
            "synthetic_calibration": (
                "Known-truth simulations check implementation and scenario recovery, "
                "not real-world audience validity."
            ),
            "structural_bounds": (
                "LP/ILP ranges follow from the rules alone; several limits are "
                "approached only in the strict-ordering limit."
            ),
            "factor_associations": (
                "Fan-channel coefficients decompose model-estimated support and are "
                "conditional associations, not causal effects."
            ),
            "policy_analysis": (
                "The nu-rule evaluation covers the defined technical, audience and "
                "stability metrics; ratings or satisfaction need other data."
            ),
            "tentative_rules": (
                "Season 33 regular weeks use a tentative direct-elimination "
                "assumption; season 17's two-night finale is descriptive only."
            ),
        },
    }


def run_research(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    contestants: pd.DataFrame,
    output_dir: str | Path = OUTPUTS,
    tuning_draws: int = 4000,
    final_draws: int = 20000,
    keep_samples: int = 2000,
    n_paths: int = 10,
    factor_bootstrap: int = 100,
    placement_bootstrap: int = 200,
    calibration_batches: int = 2,
    calibration_draws: int = 5000,
) -> dict:
    """Execute the complete research workflow and write its outputs."""
    output_dir = Path(output_dir)
    model_dir, analysis_dir = _prepare_directories(output_dir)
    inference = _run_inference_stage(
        panel,
        events,
        model_dir,
        tuning_draws,
        final_draws,
        keep_samples,
        calibration_batches,
        calibration_draws,
    )
    rules = _run_rule_stage(
        inference.samples, inference.estimates, analysis_dir
    )
    factors = _run_factor_stage(
        panel,
        contestants,
        inference.samples,
        inference.selected,
        analysis_dir,
        n_paths,
        factor_bootstrap,
        placement_bootstrap,
    )
    policy = _run_policy_stage(inference.samples, analysis_dir)
    summary = _build_summary(
        panel,
        inference,
        rules,
        factors,
        policy,
        final_draws,
        keep_samples,
    )
    (output_dir / "research_summary.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """Parse arguments and run the complete research workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    parser.add_argument("--tuning-draws", type=int, default=4000)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--keep-samples", type=int, default=2000)
    parser.add_argument("--n-paths", type=int, default=10)
    parser.add_argument("--factor-bootstrap", type=int, default=100)
    parser.add_argument("--placement-bootstrap", type=int, default=200)
    parser.add_argument("--calibration-batches", type=int, default=2)
    parser.add_argument("--calibration-draws", type=int, default=5000)
    parser.add_argument("--skip-foundation", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="reduced draws and bootstraps for a fast smoke run",
    )
    args = parser.parse_args()
    if args.quick:
        args.tuning_draws = 1500
        args.draws = 4000
        args.keep_samples = 800
        args.n_paths = 4
        args.factor_bootstrap = 10
        args.placement_bootstrap = 30
        args.calibration_batches = 1
        args.calibration_draws = 2000
    if not args.skip_foundation:
        run_pipeline(output_dir=args.output_dir)
    panel = pd.read_csv(PROCESSED_DATA / "panel.csv")
    events = pd.read_csv(PROCESSED_DATA / "events.csv")
    contestants = pd.read_csv(PROCESSED_DATA / "contestants.csv")
    summary = run_research(
        panel,
        events,
        contestants,
        output_dir=args.output_dir,
        tuning_draws=args.tuning_draws,
        final_draws=args.draws,
        keep_samples=args.keep_samples,
        n_paths=args.n_paths,
        factor_bootstrap=args.factor_bootstrap,
        placement_bootstrap=args.placement_bootstrap,
        calibration_batches=args.calibration_batches,
        calibration_draws=args.calibration_draws,
    )
    print(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
