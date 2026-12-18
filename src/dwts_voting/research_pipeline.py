"""End-to-end research pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import simulate_calibration
from .counterfactual import (
    alignment_metrics,
    compare_rules,
    controversial_cases,
    finale_rule_comparison,
    perturbation_flips,
)
from .factors import build_factor_frame, fit_channels, fit_placements
from .feasibility import feasibility_table
from .filter import infer
from .paths import OUTPUTS, PROCESSED_DATA
from .pipeline import run_pipeline
from .policy import finale_policy, policy_analysis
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


def _csv(path: Path, frame: pd.DataFrame) -> None:
    """Write a UTF-8 with BOM CSV without the index."""
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _run_inference_stage(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    model_dir: Path,
    tuning_draws: int,
    final_draws: int,
    keep_samples: int,
    calibration_batches: int,
    calibration_draws: int,
    workers: int = 1,
) -> InferenceOutputs:
    """Tune, filter, validate and calibrate; write the model outputs."""
    print("== tuning on development seasons 1-21 ==", flush=True)
    tuning, selected = tune_hyperparameters(
        panel, events, draws=tuning_draws, workers=workers
    )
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
            "judge_total",
        ]
    ].rename(columns={"judge_total": "recorded_week_judge_total"})
    estimates = estimates.merge(
        static,
        on=["contestant_id", "season", "week"],
        how="left",
        validate="one_to_one",
    )
    estimates["evidence_level"] = estimates.estimate_status.map({
        "conditioned": "event_conditioned_estimate",
        "conditioned_low_ess": "event_conditioned_low_ess",
        "descriptive_only": "descriptive_unresolved_window",
        "unconstrained": "unconstrained_latent_vote_share",
        "prior_fallback_no_compatible_draw": "fallback_not_event_conditioned",
    })
    _csv(model_dir / "fan_vote_estimates.csv", estimates)
    _csv(model_dir / "weekly_diagnostics.csv", weekly)
    _csv(model_dir / "hyperparameter_tuning.csv", tuning)
    _csv(model_dir / "ablation_metrics.csv", ablation_table(tuning, selected))
    validation, finale_validation = validation_tables(weekly)
    validation["evidence_level"] = "rolling_outcome_validation_not_vote_accuracy"
    _csv(model_dir / "validation_metrics.csv", validation)
    _csv(model_dir / "finale_validation.csv", finale_validation)
    consistency = historical_consistency(weekly)
    (model_dir / "historical_consistency.json").write_text(
        json.dumps(json_safe(consistency), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("== structural feasibility ranges ==", flush=True)
    feasibility = feasibility_table(panel, events)
    feasibility["evidence_level"] = "rule_implied_bounds_not_estimates"
    _csv(model_dir / "feasibility_bounds.csv", feasibility)

    if calibration_batches > 0:
        print("== synthetic recovery calibration ==", flush=True)
        calibration, detail, calibration_weekly = simulate_calibration(
            selected, batches=calibration_batches, draws=calibration_draws
        )
        _csv(model_dir / "simulation_calibration.csv", calibration)
        _csv(model_dir / "simulation_calibration_estimates.csv", detail)
        _csv(model_dir / "simulation_calibration_diagnostics.csv", calibration_weekly)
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
    single_summaries = []
    for regime in ["prior_predictive", "posterior"]:
        rule_weekly, rule_season, rule_summary = compare_rules(samples, regime)
        rule_weekly["regime"] = regime
        rule_season["regime"] = regime
        rule_summary["regime"] = regime
        rule_outputs[regime] = (rule_weekly, rule_season, rule_summary)
        single = compare_rules(samples, regime, single_only=True)[2]
        single_summaries.append(single.assign(regime=regime))
    _csv(
        analysis_dir / "rule_summary_single.csv",
        pd.concat(single_summaries, ignore_index=True),
    )
    _csv(
        analysis_dir / "rule_weekly_comparison.csv",
        pd.concat([v[0] for v in rule_outputs.values()]),
    )
    _csv(
        analysis_dir / "rule_season_comparison.csv",
        pd.concat([v[1] for v in rule_outputs.values()]),
    )
    _csv(
        analysis_dir / "rule_summary.csv",
        pd.concat([v[2] for v in rule_outputs.values()]),
    )
    alignment_weekly, alignment_summary = alignment_metrics(
        samples, "prior_predictive"
    )
    _csv(analysis_dir / "alignment_weekly.csv", alignment_weekly)
    _csv(analysis_dir / "alignment_summary.csv", alignment_summary)
    flip_frames = []
    for regime in ("prior_predictive", "posterior"):
        for delta in (0.005, 0.01, 0.02):
            flip_weekly, flip_summary = perturbation_flips(
                samples, regime, delta=delta
            )
            flip_frames.append(
                (
                    flip_weekly.assign(delta=delta, regime=regime),
                    flip_summary.assign(delta=delta, regime=regime),
                )
            )
    _csv(
        analysis_dir / "perturbation_weekly.csv",
        pd.concat([f[0] for f in flip_frames]),
    )
    _csv(
        analysis_dir / "perturbation_summary.csv",
        pd.concat([f[1] for f in flip_frames]),
    )
    cases, case_weekly = controversial_cases(samples, estimates)
    cases["evidence_level"] = "model_based_counterfactual"
    _csv(analysis_dir / "controversial_cases.csv", cases)
    _csv(analysis_dir / "controversial_weekly.csv", case_weekly)
    finales = finale_rule_comparison(samples)
    _csv(analysis_dir / "finale_rule_comparison.csv", finales)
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
    no_judge_samples: dict | None = None,
) -> FactorOutputs:
    """Fit the crossed REML channels and the official placement model."""
    print("== season paths and crossed REML models ==", flush=True)
    paths = all_season_paths(samples, n_paths=n_paths, **selected)
    frame = build_factor_frame(
        panel, contestants, paths, samples, n_paths_used=n_paths
    )
    fitted = fit_channels(frame, n_bootstrap=factor_bootstrap)
    channel_table = fitted.coefficients.assign(
        evidence_level="conditional_association_not_causal"
    )
    _csv(analysis_dir / "factor_channel_coefficients.csv", channel_table)
    _csv(analysis_dir / "factor_variance_components.csv", fitted.variances)
    _csv(analysis_dir / "factor_partner_effects.csv", fitted.partners)
    variants = {
        "exclude_relay_week": (paths, samples, {"exclude_relay_week": True}),
        "exclude_allstar_season_15": (
            paths,
            samples,
            {"exclude_seasons": (15,)},
        ),
    }
    if no_judge_samples is not None:
        alternative = all_season_paths(
            no_judge_samples, n_paths=n_paths, **{**selected, "beta": 0.0}
        )
        variants["beta_zero"] = (alternative, no_judge_samples, {})
    sensitivity_rows = [
        channel_table.assign(
            variant="main", n_contestant_weeks=len(frame.rows)
        )
    ]
    for label, (path_collection, particle_collection, kwargs) in variants.items():
        print(f"  factor sensitivity: {label}", flush=True)
        variant = build_factor_frame(
            panel,
            contestants,
            path_collection,
            particle_collection,
            n_paths_used=n_paths,
            reference_scales=(frame.scale_judge, frame.scale_fan),
            **kwargs,
        )
        result = fit_channels(variant, n_bootstrap=0).coefficients
        sensitivity_rows.append(
            result.assign(
                variant=label, n_contestant_weeks=len(variant.rows)
            )
        )
    _csv(
        analysis_dir / "factor_sensitivity.csv",
        pd.concat(sensitivity_rows, ignore_index=True),
    )
    print("  official placement model", flush=True)
    placement, partners = fit_placements(
        contestants, n_bootstrap=placement_bootstrap
    )
    placement["evidence_level"] = "recorded_placements_association"
    _csv(analysis_dir / "placement_model.csv", placement)
    _csv(analysis_dir / "placement_partner_effects.csv", partners)
    return FactorOutputs(channel_table=channel_table, placement=placement)


def _run_policy_stage(samples: dict, analysis_dir: Path) -> PolicyOutputs:
    """Evaluate the paired compression policy on both regimes."""
    print("== paired compression-policy evaluation ==", flush=True)
    primary = policy_analysis(samples, "prior_predictive")
    other = policy_analysis(
        samples, "posterior", locked_selections=primary["selections"]
    )
    policy_results = {"prior_predictive": primary, "posterior": other}
    exports = {
        "policy_grid.csv": "scope_table",
        "policy_weekly.csv": "weekly_table",
        "policy_season_table.csv": "season_table",
        "policy_historical_grid.csv": "historical_scope_table",
        "policy_historical_holdout.csv": "historical_holdout",
    }
    for filename, key in exports.items():
        result = pd.concat(
            [
                table[key].assign(regime=regime)
                for regime, table in policy_results.items()
            ],
            ignore_index=True,
        )
        _csv(analysis_dir / filename, result)
    historical_comparison = []
    save_assumptions = (
        ("uniform_save", 0.0),
        ("log3", float(np.log(3))),
        ("review_lowest_judge", np.inf),
    )
    for label, gamma in save_assumptions:
        analysis = (
            primary
            if gamma == 0.0
            else policy_analysis(
                samples,
                "prior_predictive",
                locked_selections=primary["selections"],
                gamma=gamma,
            )
        )
        historical_comparison.append(
            analysis["historical_holdout"].assign(save_assumption=label)
        )
    _csv(
        analysis_dir / "policy_save_sensitivity.csv",
        pd.concat(historical_comparison, ignore_index=True),
    )
    _csv(
        analysis_dir / "policy_finales.csv",
        pd.concat(
            [finale_policy(samples, regime) for regime in policy_results],
            ignore_index=True,
        ),
    )
    policy_selection = {
        regime: {
            "selection_basis": (
                "prior predictive samples from development seasons 1-21, "
                "excluding the four case seasons"
            ),
            "selections": {
                str(tol): item for tol, item in result["selections"].items()
            },
            "holdout": result["holdout"],
            "holdout_by_tolerance": {
                str(tol): item
                for tol, item in result["holdout_by_tolerance"].items()
            },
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
                "Pre-update metrics evaluate elimination and finale outcomes, "
                "not vote accuracy."
            ),
            "synthetic_calibration": (
                "Known-truth simulations check implementation and scenario "
                "recovery, not real-world audience validity."
            ),
            "structural_bounds": (
                "LP/ILP ranges follow from the rules alone; several limits "
                "are approached only in the strict-ordering limit."
            ),
            "factor_associations": (
                "Fan-channel coefficients decompose model-estimated support "
                "and are conditional associations, not causal effects."
            ),
            "policy_analysis": (
                "The nu-rule evaluation covers the defined technical, "
                "audience and stability metrics; ratings or satisfaction "
                "need other data."
            ),
            "tentative_rules": (
                "Season 33 regular weeks use tentative direct elimination. "
                "Staged finales and Season 18 week 2 are descriptive "
                "pending aligned windows."
            ),
            "event_windows": (
                "Verified carryover windows and mixed events enter the "
                "registered joint likelihoods; pending windows and excluded "
                "special events remain descriptive and out of validation "
                "denominators."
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
    _, _, no_judge = infer(
        panel,
        events,
        **{**inference.selected, "beta": 0.0},
        draws=final_draws,
        seed=INFERENCE_SEED,
        keep_prior=keep_samples,
        keep_posterior=keep_samples,
        keep_estimates=False,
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
        no_judge_samples=no_judge,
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
