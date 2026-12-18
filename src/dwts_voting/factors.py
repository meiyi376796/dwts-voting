"""Association models for celebrity attributes and professional partners."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import helmert

from .contexts import WeekSamples
from .event_evidence import TEMPORARY_PARTNER_WEEKS
from .filter import centred_log
from .reml import REMLDesign
from .rules import judge_zscore

PARTNER_ALIASES = {
    "Valentin Chmerkovskiy": "Val Chmerkovskiy",
    "Kym Herjavec": "Kym Johnson",
}
RELAY_EVENT = (34, 9)
BASELINE_INDUSTRY = "Actor/Actress"


def normalise_partner(
    name: str, aliases: dict[str, str] | None = None
) -> str:
    """Map a professional partner's name variants to one identity."""
    mapping = PARTNER_ALIASES if aliases is None else aliases
    return mapping.get(name, name)


def partner_experience(contestants: pd.DataFrame) -> pd.DataFrame:
    """Count distinct earlier seasons, using one stable ID for every partner."""
    people = contestants[["contestant_id", "season", "ballroom_partner"]].copy()
    people["partner_id"] = people.ballroom_partner.map(normalise_partner)
    seasons = (
        people[["partner_id", "season"]]
        .drop_duplicates()
        .sort_values(["partner_id", "season"])
    )
    seasons["pro_experience"] = seasons.groupby("partner_id").cumcount()
    merged = people.merge(
        seasons, on=["partner_id", "season"], validate="many_to_one"
    )
    return merged[["contestant_id", "partner_id", "pro_experience"]]


def industry_groups(
    contestants: pd.DataFrame,
    dev_seasons: tuple[int, int] = (1, 21),
    minimum_records: int = 10,
) -> dict[str, str]:
    """Group industries with at least ten development-season records."""
    counts = contestants.loc[
        contestants.season.between(*dev_seasons), "industry"
    ].value_counts()
    return {
        name: name if counts.get(name, 0) >= minimum_records else "Other"
        for name in contestants.industry.unique()
    }


@dataclass
class FactorFrame:
    """Contestant-week rows with covariates and channel responses."""

    rows: pd.DataFrame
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
    reference_scales: tuple[float, float] | None = None,
) -> FactorFrame:
    """Match aligned weekly scores to joint posterior paths."""
    rows = []
    for (season, week), array in sorted(paths.items()):
        context = samples[(season, week)].context
        if context.vote_scope != "weekly" or (
            context.likelihood_one and context.kind != "none"
        ):
            continue
        if (season, week) in TEMPORARY_PARTNER_WEEKS:
            continue
        if season in exclude_seasons or (
            exclude_relay_week and (season, week) == RELAY_EVENT
        ):
            continue
        if array.shape[0] < n_paths_used:
            raise ValueError(f"Insufficient trajectories for {context.event_id}")
        block = pd.DataFrame({
            "season": season,
            "week": week,
            "contestant_id": context.contestant_ids,
            **{
                f"fan_z_p{p}": values
                for p, values in enumerate(centred_log(array[:n_paths_used]))
            },
        })
        rows.append(block)
    if not rows:
        raise ValueError("No matching same-window observations for the factor model")
    base = panel.merge(
        pd.concat(rows, ignore_index=True),
        on=["season", "week", "contestant_id"],
        how="inner",
        validate="one_to_one",
    )
    base = base.merge(
        partner_experience(contestants),
        on="contestant_id",
        how="left",
        validate="many_to_one",
    )
    base["industry_group"] = base.industry.map(
        industry_groups(contestants, dev_seasons)
    ).fillna("Other")
    base["age10"] = (base.age - 40.0) / 10.0
    base["cs_id"] = base.contestant_id
    base["week_block"] = base.season
    base["judge_response"] = base.groupby(["season", "week"]).judge_avg.transform(
        lambda values: judge_zscore(values.to_numpy(float))
    )
    base = base.sort_values(["season", "week", "contestant_id"]).reset_index(
        drop=True
    )
    dev = base[base.season.between(*dev_seasons)]
    if reference_scales is None:
        j_scale = float(dev.judge_response.std(ddof=0))
        f_scale = float(
            np.median(dev[[f"fan_z_p{k}" for k in range(n_paths_used)]].std(ddof=0))
        )
        reference_scales = (j_scale, f_scale)
    j_scale, f_scale = tuple(
        value if np.isfinite(value) and value > 0 else 1.0
        for value in reference_scales
    )
    return FactorFrame(base, j_scale, f_scale, n_paths_used)


def _fixed_design(rows: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Fixed-effect design with one baseline industry indicator."""
    predictors = [
        rows.age10.to_numpy(float),
        rows.pro_experience.to_numpy(float),
    ]
    names = ["age10", "pro_experience"]
    industries = sorted(rows.industry_group.unique())
    baseline = BASELINE_INDUSTRY if BASELINE_INDUSTRY in industries else industries[0]
    for industry in industries:
        if industry != baseline:
            predictors.append(rows.industry_group.eq(industry).to_numpy(float))
            names.append(f"industry[{industry}]")
    return np.column_stack(predictors), names


def _indicator(values: pd.Series) -> tuple[sparse.csr_matrix, list[str]]:
    """Indicator matrix with sorted levels."""
    levels = sorted(values.unique())
    columns = pd.Categorical(values, categories=levels).codes
    matrix = sparse.csr_matrix(
        (np.ones(len(values)), (np.arange(len(values)), columns)),
        shape=(len(values), len(levels)),
    )
    return matrix, levels


@dataclass
class ChannelFit:
    """One fitted channel with coefficients and variance components."""

    params: pd.Series
    variance_partner: float
    variance_cs: float
    variance_residual: float
    converged: bool
    partner_effects: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float)
    )
    at_boundary: bool = False


@dataclass
class ChannelDesign:
    """Sparse design shared by judge and fan fits."""

    model: REMLDesign
    names: list[str]
    partners: list[str]
    judge: np.ndarray
    fan: np.ndarray

    def fit(self, channel: str, path_index: int = 0) -> ChannelFit:
        """Fit one channel at the requested path index."""
        y = self.fan[:, path_index] if channel == "fan" else self.judge
        result = self.model.fit(y)
        return ChannelFit(
            pd.Series(result.coefficients, index=self.names),
            *result.component_variances,
            result.residual_variance,
            result.converged,
            pd.Series(
                result.random_effects[: len(self.partners)], index=self.partners
            ),
            result.at_boundary,
        )


def _channel_design(frame: FactorFrame) -> ChannelDesign:
    """Build the Helmert week contrasts and crossed random effects."""
    r = frame.rows.reset_index(drop=True)
    matrices = []
    for indices in r.groupby(["week_block", "week"], sort=True).indices.values():
        if len(indices) < 2:
            continue
        q = helmert(len(indices))
        columns = np.broadcast_to(indices, q.shape)
        local = sparse.csr_matrix(
            (q.ravel(), (np.repeat(np.arange(len(q)), len(indices)), columns.ravel())),
            shape=(len(q), len(r)),
        )
        matrices.append(local)
    q = sparse.vstack(matrices, format="csr")
    fixed, names = _fixed_design(r)
    zp, partners = _indicator(r.partner_id)
    zc, _ = _indicator(r.cs_id)
    design = REMLDesign(q @ fixed, ((q @ zp).tocsc(), (q @ zc).tocsc()))
    y_judge = q @ r.judge_response.to_numpy(float) / frame.scale_judge
    y_fan = (
        q @ r[[f"fan_z_p{k}" for k in range(frame.n_paths)]].to_numpy(float)
        / frame.scale_fan
    )
    return ChannelDesign(design, names, partners, y_judge, y_fan)


def _bootstrap_frame(
    frame: FactorFrame, seasons: np.ndarray, rng: np.random.Generator
) -> FactorFrame:
    """Copy week and contestant random effects, retaining cross-season partners."""
    path_by_season = {
        s: int(rng.integers(frame.n_paths)) for s in np.unique(seasons)
    }
    blocks = []
    for copy_id, season in enumerate(seasons):
        block = frame.rows[frame.rows.season.eq(season)].copy()
        block["fan_z_p0"] = block[f"fan_z_p{path_by_season[season]}"]
        block["cs_id"] = block.contestant_id + f"#{copy_id}"
        block["week_block"] = copy_id
        blocks.append(block)
    rows = pd.concat(blocks, ignore_index=True)
    return FactorFrame(rows, frame.scale_judge, frame.scale_fan, 1)


def _interval(values: Iterable[float]) -> tuple[float, float]:
    """Empirical 95 percent interval over finite bootstrap draws."""
    array = np.asarray(list(values), dtype=float)
    values = array[np.isfinite(array)]
    if len(values) >= 2:
        return tuple(map(float, np.quantile(values, [0.025, 0.975])))
    return (np.nan, np.nan)


def _estimate_rows(
    values: list[pd.Series], name: str
) -> tuple[float, float]:
    """Interval for one named estimate across bootstrap draws."""
    return _interval(item.get(name, np.nan) for item in values)


@dataclass
class ChannelOutputs:
    """Two-channel fits plus partner effects."""

    coefficients: pd.DataFrame
    variances: pd.DataFrame
    partners: pd.DataFrame


def fit_channels(
    frame: FactorFrame, n_bootstrap: int = 100, seed: int = 202631
) -> ChannelOutputs:
    """Fit judge and fan channels with season-block bootstrap."""
    design = _channel_design(frame)
    rng = np.random.default_rng(seed)
    judge = design.fit("judge")
    paths = [design.fit("fan", p) for p in range(frame.n_paths)]
    usable = [fit for fit in paths if fit.converged]
    if not judge.converged or not usable:
        raise RuntimeError("Primary channel fit failed to converge")
    fan_params = pd.concat(
        [fit.params for fit in usable], axis=1
    ).mean(axis=1)
    fan_partners = pd.concat(
        [fit.partner_effects for fit in usable], axis=1
    ).mean(axis=1)
    seasons = np.array(sorted(frame.rows.season.unique()))
    boot = []
    failures: Counter = Counter()
    for _ in range(n_bootstrap):
        take = rng.choice(seasons, len(seasons), replace=True)
        try:
            bootstrap = _channel_design(_bootstrap_frame(frame, take, rng))
            fan_b, judge_b = bootstrap.fit("fan"), bootstrap.fit("judge")
            status = (
                "ok"
                if fan_b.converged and judge_b.converged
                else "not_converged"
            )
            if status == "ok":
                boot.append((fan_b, judge_b))
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
            status = type(exc).__name__
        if status != "ok":
            failures[status] += 1

    fan_bs = [f.params for f, _ in boot]
    j_bs = [j.params for _, j in boot]
    deltas = [f.params - j.params for f, j in boot]
    common = dict(
        n_bootstrap_requested=n_bootstrap,
        n_bootstrap_ok=len(boot),
        n_bootstrap_failed=n_bootstrap - len(boot),
        bootstrap_failure_reasons=" | ".join(
            f"{key}={value}" for key, value in sorted(failures.items())
        ),
        n_paths_requested=frame.n_paths,
        n_paths_ok=len(usable),
    )
    coefficients = pd.DataFrame([
        dict(
            term=term,
            beta_fan=fan_params[term],
            beta_judge=judge.params[term],
            beta_fan_original=fan_params[term] * frame.scale_fan,
            beta_judge_original=judge.params[term] * frame.scale_judge,
            beta_fan_ci=_estimate_rows(fan_bs, term),
            beta_judge_ci=_estimate_rows(j_bs, term),
            delta_beta=fan_params[term] - judge.params[term],
            delta_beta_ci=_estimate_rows(deltas, term),
            n_delta_bootstrap_usable=sum(
                pd.notna(item.get(term)) for item in deltas
            ),
            **common,
        )
        for term in design.names
    ])
    variances = pd.DataFrame([
        dict(
            channel=channel,
            variance_partner=np.mean([fit.variance_partner for fit in fits]),
            variance_cs=np.mean([fit.variance_cs for fit in fits]),
            variance_residual=np.mean([fit.variance_residual for fit in fits]),
            n_boundary_fits=sum(fit.at_boundary for fit in fits),
            n_fits=len(fits),
        )
        for channel, fits in (("fan", usable), ("judge", [judge]))
    ])
    counts = frame.rows.groupby("partner_id").agg(
        n_partnerships=("contestant_id", "nunique"),
        n_seasons=("season", "nunique"),
        n_contestant_weeks=("week", "size"),
    )
    partner_rows = []
    for channel, point, bootstrap_fits in (
        ("fan", fan_partners, [f for f, _ in boot]),
        ("judge", judge.partner_effects, [j for _, j in boot]),
    ):
        for partner, estimate in point.items():
            effects = [
                fit.partner_effects[partner]
                for fit in bootstrap_fits
                if partner in fit.partner_effects
            ]
            lo, hi = _interval(effects)
            partner_rows.append(
                dict(
                    channel=channel,
                    partner_id=partner,
                    effect=estimate,
                    ci_low=lo,
                    ci_high=hi,
                    n_bootstrap_present=len(effects),
                    **counts.loc[partner].to_dict(),
                )
            )
    return ChannelOutputs(
        coefficients, variances, pd.DataFrame(partner_rows)
    )


def _placement_input(contestants: pd.DataFrame) -> pd.DataFrame:
    """Standardised final placements with exponent covariates."""
    eligible = contestants.loc[~contestants.is_withdrew].merge(
        partner_experience(contestants),
        on="contestant_id",
        validate="one_to_one",
    )
    ranks = eligible.groupby("season").placement.rank(method="average")
    sizes = eligible.groupby("season").contestant_id.transform("size")
    eligible["y_end"] = 1.0 - (ranks - 1.0) / (sizes - 1.0)
    eligible["age10"] = (eligible.age - 40.0) / 10.0
    eligible["industry_group"] = (
        eligible.industry.map(industry_groups(contestants)).fillna("Other")
    )
    eligible["season_block"] = eligible.season
    return eligible


def _fit_placement(
    eligible: pd.DataFrame,
) -> tuple:
    """Fit the standardised placement response with season fixed effects."""
    fixed, names = _fixed_design(eligible)
    season = pd.get_dummies(eligible.season_block, drop_first=True, dtype=float)
    x = np.column_stack((np.ones(len(eligible)), fixed, season.to_numpy()))
    labels = [
        "Intercept",
        *names,
        *(f"season[{s}]" for s in season.columns),
    ]
    partner, ids = _indicator(eligible.partner_id)
    result = REMLDesign(x, (partner,)).fit(eligible.y_end.to_numpy(float))
    return (
        result,
        pd.Series(result.coefficients, index=labels),
        pd.Series(result.random_effects, index=ids),
    )


def fit_placements(
    contestants: pd.DataFrame, n_bootstrap: int = 200, seed: int = 202634
) -> tuple:
    """Fit standardised recorded placements with season fixed effects."""
    eligible = _placement_input(contestants)
    point, coefs, effects = _fit_placement(eligible)
    if not point.converged:
        raise RuntimeError("Placement model fit failed to converge")
    rng = np.random.default_rng(seed)
    seasons = eligible.season.unique()
    boot_coefs, boot_effects = [], []
    failures: Counter = Counter()
    for _ in range(n_bootstrap):
        take = rng.choice(seasons, len(seasons), replace=True)
        sample = pd.concat(
            [
                eligible[eligible.season.eq(s)].assign(season_block=c)
                for c, s in enumerate(take)
            ],
            ignore_index=True,
        )
        try:
            fitted, b, u = _fit_placement(sample)
            status = "ok" if fitted.converged else "not_converged"
            if status == "ok":
                boot_coefs.append(b)
                boot_effects.append(u)
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
            status = type(exc).__name__
        if status != "ok":
            failures[status] += 1
    n_ok = len(boot_coefs)
    main_rows = []
    for term, coefficient in coefs.items():
        if term.startswith("season["):
            continue
        lo, hi = _estimate_rows(boot_coefs, term)
        main_rows.append(
            dict(
                term=term,
                coefficient=coefficient,
                ci_low=lo,
                ci_high=hi,
                n_season_records=len(eligible),
                partner_variance=point.component_variances[0],
                residual_variance=point.residual_variance,
                point_converged=point.converged,
                point_optimizer=point.optimizer,
                point_boundary=point.at_boundary,
                n_bootstrap_requested=n_bootstrap,
                n_bootstrap_ok=n_ok,
                n_bootstrap_failed=n_bootstrap - n_ok,
                bootstrap_ci_status="available" if n_ok >= 2 else "unavailable",
                bootstrap_failure_reasons=" | ".join(
                    f"{key}={value}"
                    for key, value in sorted(failures.items())
                ),
            )
        )
    counts = eligible.groupby("partner_id").agg(
        n_partnerships=("contestant_id", "nunique"),
        n_seasons=("season", "nunique"),
    )
    partner_rows = []
    for partner, effect in effects.items():
        draws = [
            draw[partner] for draw in boot_effects if partner in draw
        ]
        lo, hi = _interval(draws)
        partner_rows.append(
            dict(
                partner_id=partner,
                effect=effect,
                ci_low=lo,
                ci_high=hi,
                n_bootstrap_present=len(draws),
                **counts.loc[partner].to_dict(),
            )
        )
    return pd.DataFrame(main_rows), pd.DataFrame(partner_rows)
