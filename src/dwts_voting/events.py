"""Settlement-event table.

Each row is one season-week settlement event with its lineup, scoring window,
elimination set (or finale order), rule method, elimination mode and tie
policy. Unverified events stay descriptive and leave validation denominators.
"""

from __future__ import annotations

import pandas as pd

from .rules import season_policy

# Settlement weeks whose judge totals span several CSV weeks.
SCORE_WINDOWS: dict[tuple[int, int], tuple[int, ...]] = {
    (33, 2): (1, 2),  # two-week carryover scoring with a double elimination
}

# Settlement weeks kept descriptive (likelihood 1, out of validation).
UNVERIFIED_EVENTS: dict[tuple[int, int], str] = {
    (17, 11): "two-night finale; CSV holds per-judge averages",
}

TENTATIVE_NOTE = "regular-week process tentative for season 33"


def _event_id(season: int, week: int) -> str:
    """Stable Sxx-Wxx identifier for one season-week."""
    return f"S{int(season):02d}-W{int(week):02d}"


def build_event_table(panel: pd.DataFrame, contestants: pd.DataFrame) -> pd.DataFrame:
    """Build one row per settlement event plus administrative eligibility records."""
    records = []
    last_week = panel.groupby("season")["week"].max().to_dict()
    for (season, week), group in panel.groupby(["season", "week"], sort=True):
        season, week = int(season), int(week)
        policy = season_policy(season)
        eliminated = group[group["is_eliminated"]]
        k = len(eliminated)
        finale = week == last_week[season]
        notes = []
        verified = True
        if finale:
            if k:
                kind = "finale_staged"
                notes.append(
                    "staged finale: lowest combined leaves, then the final ordering"
                )
            else:
                kind = "finale"
            mode = "ordering"
            if (season, week) in UNVERIFIED_EVENTS:
                verified = False
                notes.append(UNVERIFIED_EVENTS[(season, week)])
        elif k:
            kind = "elimination"
            if k == 1:
                mode = policy.mode
                if not policy.mode_verified:
                    notes.append(TENTATIVE_NOTE)
            else:
                # Multi-eliminations use direct rules; save is single-only.
                mode = "direct"
                if policy.mode == "save":
                    notes.append("multi-elimination in a save season: direct rules")
        else:
            kind = "none"
            mode = "none"
        score_weeks = SCORE_WINDOWS.get((season, week), (week,))
        if len(score_weeks) > 1:
            notes.append(f"cumulative scoring window {score_weeks}")
            if not policy.mode_verified:
                notes.append(TENTATIVE_NOTE)
        candidates = group.sort_values("contestant_id")
        records.append(
            {
                "event_id": _event_id(season, week),
                "season": season,
                "week": week,
                "kind": kind,
                "method": policy.method,
                "mode": mode,
                "tie_policy": policy.tie_policy,
                "mode_verified": policy.mode_verified,
                "score_weeks": "+".join(str(w) for w in score_weeks),
                "n_candidates": len(candidates),
                "candidate_ids": "|".join(candidates.contestant_id),
                "k_eliminated": k,
                "eliminated_ids": "|".join(
                    eliminated.sort_values("contestant_id").contestant_id
                ),
                "eliminated_names": " | ".join(
                    eliminated.sort_values("contestant_id").celebrity_name
                ),
                "finalist_names": " | ".join(
                    candidates.loc[candidates.is_finalist, "celebrity_name"]
                ),
                "verified": verified,
                "in_validation": bool(verified and kind != "none"),
                "likelihood_one": not verified,
                "notes": "; ".join(notes),
            }
        )
    # Administrative eligibility records: withdrawals and pre-announced exits.
    for row in contestants.itertuples():
        if row.is_withdrew:
            records.append(
                {
                    "event_id": (
                        f"{_event_id(row.season, int(row.last_active_week))}-WDR"
                    ),
                    "season": int(row.season),
                    "week": int(row.last_active_week),
                    "kind": "administrative",
                    "method": season_policy(row.season).method,
                    "mode": "withdrawal",
                    "tie_policy": season_policy(row.season).tie_policy,
                    "mode_verified": True,
                    "score_weeks": str(int(row.last_active_week)),
                    "n_candidates": 1,
                    "candidate_ids": row.contestant_id,
                    "k_eliminated": 0,
                    "eliminated_ids": row.contestant_id,
                    "eliminated_names": row.celebrity_name,
                    "finalist_names": "",
                    "verified": True,
                    "in_validation": False,
                    "likelihood_one": True,
                    "notes": "administrative withdrawal; eligibility record only",
                }
            )
        elif pd.notna(row.elimination_week) and pd.notna(row.last_active_week):
            if int(row.elimination_week) > int(row.last_active_week):
                records.append(
                    {
                        "event_id": (
                            f"{_event_id(row.season, int(row.elimination_week))}-PRE"
                        ),
                        "season": int(row.season),
                        "week": int(row.elimination_week),
                        "kind": "administrative",
                        "method": season_policy(row.season).method,
                        "mode": "pre_announced_elimination",
                        "tie_policy": season_policy(row.season).tie_policy,
                        "mode_verified": True,
                        "score_weeks": "",
                        "n_candidates": 1,
                        "candidate_ids": row.contestant_id,
                        "k_eliminated": 1,
                        "eliminated_ids": row.contestant_id,
                        "eliminated_names": row.celebrity_name,
                        "finalist_names": "",
                        "verified": True,
                        "in_validation": False,
                        "likelihood_one": True,
                        "notes": (
                            "announced eliminated before performing; "
                            "no same-window scores"
                        ),
                    }
                )
    table = pd.DataFrame(records)
    return table.sort_values(["season", "week", "event_id"]).reset_index(drop=True)


def settlement_events(events: pd.DataFrame) -> pd.DataFrame:
    """The modelling events (one per scored season-week)."""
    return events[events.kind.ne("administrative")].reset_index(drop=True)


def event_score_totals(panel: pd.DataFrame, event: pd.Series) -> pd.DataFrame:
    """Candidate-level judge totals over the event's verified scoring window."""
    weeks = [int(w) for w in str(event.score_weeks).split("+") if w]
    ids = str(event.candidate_ids).split("|")
    window = panel[
        panel.season.eq(event.season)
        & panel.week.isin(weeks)
        & panel.contestant_id.isin(ids)
    ]
    totals = (
        window.groupby("contestant_id", as_index=False)
        .agg(judge_total=("judge_total", "sum"))
        .set_index("contestant_id")
        .reindex(ids)
    )
    if totals.judge_total.isna().any():
        missing = totals.index[totals.judge_total.isna()].tolist()
        raise ValueError(f"Candidates missing scores in window {weeks}: {missing}")
    totals["judge_share"] = totals.judge_total / totals.judge_total.sum()
    return totals.reset_index()
