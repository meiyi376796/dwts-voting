"""Association models for celebrity attributes and professional partners."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import sparse
from scipy.linalg import helmert
from statsmodels.regression.mixed_linear_model import MixedLM, VCSpec

from .contexts import WeekSamples
from .filter import EPS, centred_log
from .rules import judge_zscore

DEFAULT_MAJOR_INDUSTRIES = (
    "Actor/Actress",
    "Athlete",
    "TV Personality",
    "Singer/Rapper",
    "Model",
    "Comedian",
    "Social Media Personality",
)
# Known identity merges for professionals with name variants.
PARTNER_ALIASES = {
    "Valentin Chmerkovskiy": "Val Chmerkovskiy",
    "Kym Herjavec": "Kym Johnson",
}
RELAY_EVENT = (34, 9)  # anniversary relay with former champions


def normalise_partner(name: str, aliases: dict[str, str] | None = None) -> str:
    """Map a professional partner's name variants to one identity."""
    aliases = PARTNER_ALIASES if aliases is None else aliases
    return aliases.get(name, name)


def partner_experience(contestants: pd.DataFrame) -> pd.DataFrame:
    """Count recorded partnership seasons before season s for each contestant."""
    people = contestants[["contestant_id", "season", "ballroom_partner"]].copy()
    people["partner_id"] = people.ballroom_partner.map(normalise_partner)
    seen: dict[str, set[int]] = {}
    experience = {}
    for row in people.sort_values(["season", "contestant_id"]).itertuples():
        experience[row.contestant_id] = len(seen.get(row.partner_id, set()))
        seen.setdefault(row.partner_id, set()).add(int(row.season))
    people["pro_experience"] = people.contestant_id.map(experience)
    return people[["contestant_id", "partner_id", "pro_experience"]]


def industry_groups(
    contestants: pd.DataFrame,
    dev_seasons: tuple[int, int] = (1, 21),
    minimum_records: int = 10,
) -> dict[str, str]:
    """Group industries with >=10 development-season records; the rest are Other."""
    dev = contestants[
        contestants.season.between(dev_seasons[0], dev_seasons[1])
    ]
    counts = dev.industry.value_counts()
    mapping = {}
    for industry in contestants.industry.unique():
        if (
            industry in DEFAULT_MAJOR_INDUSTRIES
            and counts.get(industry, 0) >= minimum_records
        ):
            mapping[industry] = industry
        else:
            mapping[industry] = "Other"
    return mapping


@dataclass
class FactorFrame:
    """Contestant-week rows with covariates and channel responses."""

    rows: pd.DataFrame
    weeks: list[tuple[int, int]]
    scale_judge: float
    scale_fan: float
    n_paths: int


def build_factor_frame(
    panel: pd.DataFrame,
    contestants: pd.DataFrame,
    paths: dict[tuple[int, int], np.ndarray],
    samples: dict[tuple[int, int], WeekSamples],
    n_paths_used: int = 10,
    dev_seasons: tuple[int, int] = (1, 21),
    exclude_relay_week: bool = False,
    exclude_seasons: tuple[int, ...] = (),
) -> FactorFrame:
    """Assemble responses and covariates on a common scale."""
    info = partner_experience(contestants)
    industry_map = industry_groups(contestants, dev_seasons)
    base = panel.merge(info, on="contestant_id", how="left", validate="many_to_one")
    base["industry_group"] = base.industry.map(industry_map).fillna("Other")
    base["age10"] = (base.age - 40.0) / 10.0
    if exclude_relay_week:
        base = base[
            ~(base.season.eq(RELAY_EVENT[0]) & base.week.eq(RELAY_EVENT[1]))
        ]
    if exclude_seasons:
        base = base[~base.season.isin(exclude_seasons)]
    base["cs_id"] = base.contestant_id  # contestant-season random intercept
    base["judge_response"] = base.groupby(["season", "week"]).judge_avg.transform(
        lambda values: judge_zscore(values.to_numpy(float))
    )
    path_ids = list(range(n_paths_used))
    fan_columns = {p: np.full(len(base), np.nan) for p in path_ids}
    index_of = {
        (int(s), int(w), cid): idx
        for idx, (s, w, cid) in enumerate(
            zip(base.season, base.week, base.contestant_id)
        )
    }
    for (season, week), array in paths.items():
        sample = samples[(season, week)]
        centred = centred_log(array)
        for position, contestant_id in enumerate(sample.contestant_ids):
            row = index_of.get((season, week, contestant_id))
            if row is None:
                continue
            for p in path_ids:
                if p < array.shape[0]:
                    fan_columns[p][row] = centred[p, position]
    for p in path_ids:
        base[f"fan_z_p{p}"] = fan_columns[p]
    usable = base.dropna(subset=["fan_z_p0"]).reset_index(drop=True)
    dev_mask = usable.season.between(dev_seasons[0], dev_seasons[1])
    scale_judge = float(usable.loc[dev_mask, "judge_response"].std(ddof=0)) or 1.0
    fan_sds = [
        float(usable.loc[dev_mask, f"fan_z_p{p}"].std(ddof=0)) for p in path_ids
    ]
    scale_fan = float(np.median(fan_sds)) or 1.0
    return FactorFrame(
        rows=usable,
        weeks=sorted(set(zip(usable.season, usable.week))),
        scale_judge=scale_judge,
        scale_fan=scale_fan,
        n_paths=len(path_ids),
    )


def _helmert_blocks(
    frame: FactorFrame, path_index: int
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, sparse.csr_matrix, sparse.csr_matrix, list[str]
]:
    """Contrast-transformed responses and designs per week."""
    rows = frame.rows
    y_judge, y_fan = [], []
    fixed_blocks, partner_blocks, cs_blocks = [], [], []
    partner_levels = sorted(rows.partner_id.unique())
    cs_levels = sorted(rows.cs_id.unique())
    partner_index = {p: i for i, p in enumerate(partner_levels)}
    cs_index = {c: i for i, c in enumerate(cs_levels)}
    fixed_columns, fixed_names = _fixed_design(rows)
    for season, week in frame.weeks:
        mask = rows.season.eq(season) & rows.week.eq(week)
        block = rows[mask]
        n = len(block)
        if n < 3:
            continue
        q = helmert(n).T  # (n, n-1) orthonormal contrasts, Q^T Q = I
        y_judge.append(q.T @ block.judge_response.to_numpy(float))
        y_fan.append(
            q.T @ block[f"fan_z_p{path_index}"].to_numpy(float) / frame.scale_fan
        )
        fixed_blocks.append(q.T @ fixed_columns[mask.to_numpy()])
        z_partner = np.zeros((n, len(partner_levels)))
        z_partner[np.arange(n), block.partner_id.map(partner_index)] = 1.0
        partner_blocks.append(q.T @ z_partner)
        z_cs = np.zeros((n, len(cs_levels)))
        z_cs[np.arange(n), block.cs_id.map(cs_index)] = 1.0
        cs_blocks.append(q.T @ z_cs)
    return (
        np.concatenate(y_judge),
        np.concatenate(y_fan),
        np.vstack(fixed_blocks),
        sparse.csr_matrix(np.vstack(partner_blocks)),
        sparse.csr_matrix(np.vstack(cs_blocks)),
        fixed_names,
    )


FIXED_TERMS = ("age10", "pro_experience")


def _fixed_design(rows: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Fixed-effect design matrix and its column names."""
    industries = sorted(rows.industry_group.unique())
    columns = [rows[term].to_numpy(float) for term in FIXED_TERMS]
    names = list(FIXED_TERMS)
    for industry in industries:
        if industry == "Actor/Actress":
            continue  # baseline level
        columns.append((rows.industry_group == industry).to_numpy(float))
        names.append(f"industry[{industry}]")
    return np.column_stack(columns), names


@dataclass
class ChannelFit:
    """Fixed effects, variance components and convergence for one channel."""

    params: pd.Series
    variance_partner: float
    variance_cs: float
    variance_residual: float
    converged: bool


def fit_channel(
    frame: FactorFrame, path_index: int = 0, channel: str = "fan"
) -> ChannelFit:
    """Fit one channel's crossed mixed model with REML."""
    y_judge, y_fan, fixed, z_partner, z_cs, fixed_names = _helmert_blocks(
        frame, path_index
    )
    # No intercept: Helmert contrasts are orthogonal to the within-week mean.
    y = y_fan if channel == "fan" else y_judge / frame.scale_judge
    vc = VCSpec(
        names=["partner", "cs"],
        colnames=[
            [[f"partner[{j}]" for j in range(z_partner.shape[1])]],
            [[f"cs[{j}]" for j in range(z_cs.shape[1])]],
        ],
        mats=[[z_partner], [z_cs]],
    )
    model = MixedLM(
        endog=y,
        exog=fixed,
        groups=np.zeros(len(y)),
        exog_vc=vc,
    )
    result = model.fit(reml=True, method="lbfgs", maxiter=200, disp=False)
    params = pd.Series(result.fe_params, index=fixed_names)
    vcomp = list(result.vcomp)
    return ChannelFit(
        params=params,
        variance_partner=float(vcomp[0]) if len(vcomp) > 0 else np.nan,
        variance_cs=float(vcomp[1]) if len(vcomp) > 1 else np.nan,
        variance_residual=float(result.scale),
        converged=bool(result.converged),
    )


def channel_comparison(
    frame: FactorFrame,
    n_bootstrap: int = 100,
    seed: int = 202631,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate per-channel coefficients and paired differences."""
    rng = np.random.default_rng(seed)
    names = None
    per_path_params = []
    fan_variances = []
    for p in range(frame.n_paths):
        fan_fit = fit_channel(frame, path_index=p, channel="fan")
        per_path_params.append(fan_fit.params)
        fan_variances.append(
            (fan_fit.variance_partner, fan_fit.variance_cs, fan_fit.variance_residual)
        )
        names = fan_fit.params.index
    judge_fit = fit_channel(frame, path_index=0, channel="judge")
    fan_point = pd.concat(per_path_params, axis=1).mean(axis=1)
    rows = frame.rows
    seasons = np.array(sorted(rows.season.unique()))
    delta_samples = []
    fan_samples = []
    judge_samples = []
    failure_counts: dict[str, int] = {}
    for _ in range(n_bootstrap):
        take = rng.choice(seasons, size=len(seasons), replace=True)
        boot_frame = _bootstrap_frame(frame, take, rng)
        try:
            fan_fit_b = fit_channel(boot_frame, path_index=0, channel="fan")
            judge_fit_b = fit_channel(boot_frame, path_index=0, channel="judge")
        except Exception as exc:
            reason = type(exc).__name__
            failure_counts[reason] = failure_counts.get(reason, 0) + 1
            continue
        if not (fan_fit_b.converged and judge_fit_b.converged):
            # Unconverged replicates add noise, not information.
            failure_counts["not_converged"] = failure_counts.get("not_converged", 0) + 1
            continue
        fan_b = fan_fit_b.params
        judge_b = judge_fit_b.params
        fan_samples.append(fan_b)
        judge_samples.append(judge_b)
        delta_samples.append(fan_b - judge_b)
    has_boot = bool(delta_samples)
    delta = pd.concat(delta_samples, axis=1) if has_boot else None
    fan_boot = pd.concat(fan_samples, axis=1) if has_boot else None
    judge_boot = pd.concat(judge_samples, axis=1) if has_boot else None

    def _ci(frame: pd.DataFrame | None, name: str) -> tuple[float, float]:
        if frame is None or name not in frame.index:
            return (np.nan, np.nan)
        values = frame.loc[name].to_numpy(float)
        values = values[np.isfinite(values)]
        if not len(values):
            return (np.nan, np.nan)
        return tuple(float(v) for v in np.quantile(values, [0.025, 0.975]))

    table_rows = []
    n_ok = int(delta.shape[1]) if has_boot else 0
    failure_summary = ";".join(
        f"{reason}:{count}" for reason, count in sorted(failure_counts.items())
    )
    for name in names:
        table_rows.append(
            {
                "term": name,
                "beta_fan": fan_point.get(name, np.nan),
                "beta_judge": judge_fit.params.get(name, np.nan),
                "beta_fan_ci": _ci(fan_boot, name),
                "beta_judge_ci": _ci(judge_boot, name),
                "delta_beta": (
                    float(delta.loc[name].mean()) if has_boot else np.nan
                ),
                "delta_beta_ci": _ci(delta, name),
                "delta_scale": "common (dev-season sd units)",
                "n_bootstrap_requested": n_bootstrap,
                "n_bootstrap_ok": n_ok,
                "n_bootstrap_failed": n_bootstrap - n_ok,
                "bootstrap_failure_reasons": failure_summary,
            }
        )
    fan_var = np.nanmean(np.asarray(fan_variances), axis=0)
    variance_table = pd.DataFrame(
        [
            {
                "channel": "fan",
                "variance_partner": fan_var[0],
                "variance_cs": fan_var[1],
                "variance_residual": fan_var[2],
            },
            {
                "channel": "judge",
                "variance_partner": judge_fit.variance_partner,
                "variance_cs": judge_fit.variance_cs,
                "variance_residual": judge_fit.variance_residual,
            },
        ]
    )
    return pd.DataFrame(table_rows), variance_table


def _bootstrap_frame(
    frame: FactorFrame,
    seasons: np.ndarray,
    rng: np.random.Generator,
) -> FactorFrame:
    """Resample seasons, drawing one fan path index per season copy."""
    blocks = []
    for copy, season in enumerate(seasons):
        block = frame.rows[frame.rows.season.eq(season)].copy()
        path_index = int(rng.integers(0, frame.n_paths))
        block["fan_z_p0"] = block[f"fan_z_p{path_index}"]
        # Unique identities per season copy avoid shared intercepts.
        block["cs_id"] = block.contestant_id.astype(str) + f"#{copy}"
        block["partner_id"] = block.partner_id.astype(str) + f"#{copy}"
        blocks.append(block)
    resampled = pd.concat(blocks, ignore_index=True)
    weeks = sorted(set(zip(resampled.season, resampled.week)))
    return FactorFrame(
        rows=resampled,
        weeks=weeks,
        scale_judge=frame.scale_judge,
        scale_fan=frame.scale_fan,
        n_paths=1,
    )


@dataclass
class _MixedLMFit:
    """A numerically usable fit, or diagnostics after all optimizers fail."""

    result: object | None
    optimizer: str
    attempts: int
    warning_flags: tuple[str, ...]
    failure: str = ""


def _mixedlm_warning_flags(caught: list[warnings.WarningMessage]) -> tuple[str, ...]:
    """Summarise statsmodels warnings without hiding them from diagnostics."""
    flags = set()
    for item in caught:
        message = str(item.message).lower()
        if "hessian matrix" in message and "not positive definite" in message:
            flags.add("nonpositive_hessian")
        if "boundary of the parameter space" in message:
            flags.add("mle_boundary")
        if "random effects covariance is singular" in message:
            flags.add("singular_random_effects_covariance")
        if "failed to converge" in message or "optimization failed" in message:
            flags.add("optimizer_failure")
        if issubclass(item.category, RuntimeWarning):
            # Optimizers can traverse a singular covariance before recovering.
            flags.add("intermediate_numerical_warning")
    return tuple(sorted(flags))


def _mixedlm_result_is_finite(result: object) -> bool:
    """Check that a fitted MixedLM has finite, usable parameters."""
    try:
        covariance = result.cov_re.to_numpy(dtype=float)
        return bool(
            np.isfinite(result.params.to_numpy(dtype=float)).all()
            and np.isfinite(result.fe_params.to_numpy(dtype=float)).all()
            and np.isfinite(result.llf)
            and np.isfinite(result.scale)
            and result.scale > 0
            and np.isfinite(covariance).all()
            and (np.diag(covariance) >= -EPS).all()
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _mixedlm_candidates_agree(candidates: list) -> bool:
    """Cross-check fixed effects and likelihood, not Hessian-based standard errors."""
    reference = candidates[0]
    reference_fe = reference.fe_params.to_numpy(dtype=float)
    for candidate in candidates[1:]:
        if not np.allclose(
            reference_fe,
            candidate.fe_params.to_numpy(dtype=float),
            rtol=1e-5,
            atol=1e-7,
        ):
            return False
        if not np.isclose(reference.llf, candidate.llf, rtol=1e-6, atol=1e-7):
            return False
    return True


def _fit_mixedlm_stable(
    formula: str,
    data: pd.DataFrame,
    optimizers: tuple[str, ...] = ("lbfgs", "cg", "bfgs"),
) -> _MixedLMFit:
    """Fit a MixedLM and cross-check any Hessian-warning solutions."""
    failure = "no_optimizer_succeeded"
    hessian_candidates = []
    for attempts, method in enumerate(optimizers, start=1):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = smf.mixedlm(
                    formula, data, groups=data.partner_id
                ).fit(reml=True, method=method, maxiter=500, disp=False)
                # Force statsmodels' lazy likelihood evaluation inside the
                # warning capture; later optimizer comparisons reuse this value.
                _ = result.llf
        except Exception as exc:
            failure = f"{method}_{type(exc).__name__}"
            continue
        flags = _mixedlm_warning_flags(caught)
        if not result.converged:
            failure = f"{method}_not_converged"
            continue
        if not _mixedlm_result_is_finite(result):
            failure = f"{method}_nonfinite_result"
            continue
        if "nonpositive_hessian" not in flags:
            return _MixedLMFit(
                result=result,
                optimizer=method,
                attempts=attempts,
                warning_flags=flags,
            )
        failure = f"{method}_nonpositive_hessian"
        hessian_candidates.append(result)
        if len(hessian_candidates) >= 2:
            if not _mixedlm_candidates_agree(hessian_candidates):
                failure = "optimizer_disagreement"
                continue
            # Percentile bootstrap intervals use the empirical coefficient
            # distribution, not the non-positive-definite Hessian. Retain only
            # when independent optimizers agree on both fixed effects and llf.
            return _MixedLMFit(
                result=hessian_candidates[0],
                optimizer=method,
                attempts=attempts,
                warning_flags=tuple(
                    sorted(
                        set(flags)
                        | {"hessian_warning_cross_optimizer_agreement"}
                    )
                ),
            )
    return _MixedLMFit(
        result=None,
        optimizer="",
        attempts=len(optimizers),
        warning_flags=(),
        failure=failure,
    )


def placement_model(
    contestants: pd.DataFrame,
    n_bootstrap: int = 200,
    seed: int = 202632,
) -> pd.DataFrame:
    """Fit standardised final placements with audited season-block bootstrap."""
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be non-negative")
    info = partner_experience(contestants)
    data = contestants.merge(info, on="contestant_id", how="left")
    eligible = data[~data.is_withdrew].copy()
    # Re-rank placements among non-administrative exits within each season.
    eligible["rank_in_season"] = eligible.groupby("season").placement.transform(
        lambda values: values.rank(method="average")
    )
    sizes = eligible.groupby("season").contestant_id.transform("size")
    eligible["y_end"] = 1.0 - (eligible.rank_in_season - 1.0) / (sizes - 1.0)
    eligible["age10"] = (eligible.age - 40.0) / 10.0
    industry_map = industry_groups(contestants)
    eligible["industry_group"] = eligible.industry.map(industry_map).fillna("Other")
    formula = "y_end ~ age10 + pro_experience + C(industry_group) + C(season)"
    point_fit = _fit_mixedlm_stable(formula, eligible)
    if point_fit.result is None:
        raise RuntimeError(
            "Placement model has no converged, finite, Hessian-stable fit "
            f"after {point_fit.attempts} optimizers: {point_fit.failure}"
        )
    point = point_fit.result
    rng = np.random.default_rng(seed)
    seasons = np.array(sorted(eligible.season.unique()))
    boot_params = []
    failure_counts: dict[str, int] = {}
    n_retried = 0
    n_hessian_warnings = 0
    bootstrap_formula = formula.replace("C(season)", "C(bootstrap_season)")
    for _ in range(n_bootstrap):
        take = rng.choice(seasons, size=len(seasons), replace=True)
        blocks = []
        for copy, season in enumerate(take):
            block = eligible[eligible.season.eq(season)].copy()
            block["partner_id"] = block.partner_id.astype(str) + f"#{copy}"
            # A repeated season is a new bootstrap block, not extra observations
            # constrained to share the original season's fixed intercept.
            block["bootstrap_season"] = f"{season}#{copy}"
            blocks.append(block)
        sample = pd.concat(blocks, ignore_index=True)
        fit = _fit_mixedlm_stable(bootstrap_formula, sample)
        if fit.attempts > 1:
            n_retried += 1
        if fit.result is None:
            failure_counts[fit.failure] = failure_counts.get(fit.failure, 0) + 1
            continue
        if "nonpositive_hessian" in fit.warning_flags:
            n_hessian_warnings += 1
        boot_params.append(fit.result.params)
    boot = pd.concat(boot_params, axis=1) if boot_params else pd.DataFrame()
    n_ok = len(boot_params)
    if n_bootstrap == 0:
        ci_status = "not_requested"
    elif n_ok == 0:
        ci_status = "unavailable"
    elif n_ok < n_bootstrap:
        ci_status = "partial"
    elif n_hessian_warnings:
        ci_status = "ok_with_cross_checked_hessian_warnings"
    else:
        ci_status = "ok"
    failure_summary = ";".join(
        f"{reason}:{count}" for reason, count in sorted(failure_counts.items())
    )
    rows = []
    for term in point.params.index:
        if term.startswith("C(season)") or term == "Group Var":
            continue
        has_term = len(boot) > 0 and term in boot.index
        rows.append(
            {
                "term": term,
                "coefficient": point.params[term],
                "ci_low": (
                    float(np.nanquantile(boot.loc[term], 0.025))
                    if has_term
                    else np.nan
                ),
                "ci_high": (
                    float(np.nanquantile(boot.loc[term], 0.975))
                    if has_term
                    else np.nan
                ),
                "n_season_records": int(len(eligible)),
                "partner_variance": float(point.cov_re.iloc[0, 0]),
                "residual_variance": float(point.scale),
                "point_converged": True,
                "point_optimizer": point_fit.optimizer,
                "point_attempts": point_fit.attempts,
                "point_warnings": ";".join(point_fit.warning_flags),
                "n_bootstrap_requested": n_bootstrap,
                "n_bootstrap_ok": n_ok,
                "n_bootstrap_failed": n_bootstrap - n_ok,
                "n_bootstrap_retried": n_retried,
                "n_bootstrap_hessian_warnings": n_hessian_warnings,
                "bootstrap_ci_status": ci_status,
                "bootstrap_failure_reasons": failure_summary,
            }
        )
    return pd.DataFrame(rows)
