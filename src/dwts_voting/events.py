"""Scored-event data, voting-window evidence and administrative exits."""

from __future__ import annotations

import pandas as pd

from .event_evidence import (
    CARRYOVER_WINDOWS,
    DIRECT_MULTI_EVIDENCE,
    EXCLUDED_SPECIAL_EVENTS,
    MIXED_EVENTS,
    OFFICIAL_WEEK_EXCEPTIONS,
    PENDING_WINDOW_EVIDENCE,
    PROBLEM_URL,
    S18_URL,
    S30_DISNEY_SCORES,
    S32_SAVE_URL,
    S34_RULE_URL,
    SCORE_ONLY_CARRYOVER_WINDOWS,
    STAGED_SOURCES,
    TEMPORARY_PARTNER_WEEKS,
)
from .rules import season_policy


def _event_id(season: int, week: int) -> str:
    """Stable Sxx-Wxx identifier for one season-week."""
    return f"S{int(season):02d}-W{int(week):02d}"


def _weeks_text(weeks: tuple[int, ...]) -> str:
    """Join a tuple of week numbers with plus signs."""
    return "+".join(map(str, weeks))


def build_event_table(
    panel: pd.DataFrame, contestants: pd.DataFrame
) -> pd.DataFrame:
    """Build weekly events and document which observations constrain votes."""
    records = []
    last_week = panel.groupby("season")["week"].max().to_dict()
    previous_kind = {}
    for (season, week), group in panel.groupby(["season", "week"], sort=True):
        season, week = int(season), int(week)
        key = (season, week)
        policy = season_policy(season)
        candidates = group.sort_values("contestant_id")
        eliminated = candidates[candidates.is_eliminated]
        k = len(eliminated)
        mode = kind = "none"
        verified = True
        evidence = "contest_schema"
        source = PROBLEM_URL
        note = "Modelled on the contest's weekly convention and the official CSV"
        scores = votes = (week,)
        historical_score_window = str(week)
        auto_id = judge_out_id = saved_id = ""
        if week == last_week[season]:
            kind = "finale_staged" if k else "finale"
            mode = "ordering"
            if k:
                verified = False
                evidence = "stages_unresolved"
                source = STAGED_SOURCES.get(key, PROBLEM_URL)
                note = (
                    "Staged finale: weekly CSV scores cannot be aligned "
                    "segment by segment to lineup, scores and voting window"
                )
                votes = ()
                historical_score_window = "staged, per-segment unresolved"
        elif k:
            kind = "elimination"
            mode = policy.mode if k == 1 else "direct"
            if k > 1 and policy.mode == "save":
                verified = False
                evidence = "multi_process_unresolved"
                note = "multi-exit save season; automatic exit and save pending"
        after_no_cut = previous_kind.get(season) == "none"
        previous_kind[season] = kind
        if key in MIXED_EVENTS:
            auto, judge_out, saved, source = MIXED_EVENTS[key]
            name_to_id = candidates.set_index("celebrity_name").contestant_id.to_dict()
            auto_id, judge_out_id, saved_id = (
                name_to_id[n] for n in (auto, judge_out, saved)
            )
            if (
                set(eliminated.contestant_id) != {auto_id, judge_out_id}
                or saved_id in (auto_id, judge_out_id)
            ):
                raise ValueError(
                    f"Mixed-event evidence does not match the lineup at {key}"
                )
            mode = "mixed"
            verified = True
            evidence = "episode_verified"
            note = (
                "lowest combined among the bottom three exits "
                "automatically; judges save one of the other two"
            )
            if season == 9:
                note += (
                    ". An extra dance-off followed; baseline uses uniform "
                    "judge choice"
                )
            if key == (30, 4):
                source += " | " + S30_DISNEY_SCORES
                note += (
                    ". Disney two nights are merged into one CSV week; shares "
                    "refer to that settlement"
                )
        if key in CARRYOVER_WINDOWS:
            scores, source, note = CARRYOVER_WINDOWS[key]
            votes = scores
            historical_score_window = _weeks_text(scores)
            evidence = "episode_verified"
        if key in SCORE_ONLY_CARRYOVER_WINDOWS:
            scores, votes, source, note = SCORE_ONLY_CARRYOVER_WINDOWS[key]
            historical_score_window = _weeks_text(scores)
            evidence = "episode_verified"
        if key in DIRECT_MULTI_EVIDENCE:
            source = DIRECT_MULTI_EVIDENCE[key]
            note = (
                "episode source confirms multi-exit direct elimination; "
                "voting window follows the contest's corresponding week"
            )
            evidence = "episode_verified"
        if key in EXCLUDED_SPECIAL_EVENTS:
            historical_score_window, votes, source, note = (
                EXCLUDED_SPECIAL_EVENTS[key]
            )
            verified = False
            evidence = "special_window_excluded"
        if (
            verified
            and evidence == "contest_schema"
            and kind in ("elimination", "finale")
        ):
            suspicious = after_no_cut or k > 1
            if suspicious and key not in OFFICIAL_WEEK_EXCEPTIONS:
                historical_score_window, source = PENDING_WINDOW_EVIDENCE.get(
                    key, ("pending", PROBLEM_URL)
                )
                verified = False
                votes = ()
                evidence = "window_pending"
                note = (
                    "previous week had no elimination or this week has "
                    "multiple exits; settlement window pending, baseline "
                    "likelihood 1; excluded from validation until verified"
                )
        if key == (1, 2):
            note = (
                "COMAP problem places the first elimination at the end of "
                "week 2; modelled on the problem's weekly convention"
            )
        if key == (18, 2):
            verified = False
            votes = (1,)
            historical_score_window = "1"
            source = S18_URL
            evidence = "stages_unresolved"
            note = (
                "week-1 votes chose the danger pair; two exits announced "
                "separately, week-2 scores descriptive only"
            )
        if season == 33 and kind == "elimination" and verified:
            if evidence == "contest_schema":
                evidence = "tentative_rule"
            note += (
                ". Season 33 regular weeks use a tentative "
                "direct-elimination assumption"
            )
        if season == 32 and kind == "elimination" and evidence == "contest_schema":
            source = S32_SAVE_URL
        if season == 34 and kind != "none":
            if source != S34_RULE_URL:
                source += " | " + S34_RULE_URL
            note += ". Season 34 breaks combined ties by fan shares"
        if kind == "none":
            note = "no vote exit observed; latent support transition retained"
            evidence = "no_observed_outcome"
        if key in TEMPORARY_PARTNER_WEEKS:
            source = TEMPORARY_PARTNER_WEEKS[key]
            note += ". Temporary partner this week; excluded from partner associations"
        records.append({
            "event_id": _event_id(season, week),
            "season": season,
            "week": week,
            "kind": kind,
            "method": policy.method,
            "mode": mode,
            "tie_policy": policy.tie_policy,
            "mode_verified": policy.mode_verified and (verified or kind == "none"),
            "score_weeks": _weeks_text(scores),
            "historical_score_window": historical_score_window,
            "vote_weeks": _weeks_text(votes),
            "vote_scope": (
                "unresolved"
                if not verified
                else "pooled"
                if len(votes) > 1
                else "weekly"
                if votes
                else "unresolved"
            ),
            "n_candidates": len(candidates),
            "candidate_ids": "|".join(candidates.contestant_id),
            "k_eliminated": k,
            "eliminated_ids": "|".join(eliminated.contestant_id),
            "eliminated_names": " | ".join(eliminated.celebrity_name),
            "finalist_names": " | ".join(
                candidates.loc[candidates.is_finalist, "celebrity_name"]
            ),
            "auto_eliminated_id": auto_id,
            "judge_eliminated_id": judge_out_id,
            "judge_saved_id": saved_id,
            "verified": verified,
            "in_validation": bool(verified and kind != "none"),
            "likelihood_one": not verified or kind == "none",
            "evidence_status": evidence,
            "source_url": source,
            "notes": note,
        })
    for row in contestants.itertuples():
        if row.is_withdrew:
            week = int(row.last_active_week)
            suffix, mode = "WDR", "withdrawal"
            note = "administrative withdrawal recorded separately as eligibility"
            score_weeks = str(week)
            event_source = PROBLEM_URL
        elif (
            pd.notna(row.elimination_week)
            and pd.notna(row.last_active_week)
            and row.elimination_week > row.last_active_week
        ):
            week = int(row.elimination_week)
            suffix, mode = "PRE", "pre_announced_elimination"
            note = (
                "eliminated before the week's performance; recorded "
                "separately from week scores"
            )
            score_weeks = ""
            event_source = S18_URL if row.season == 18 else PROBLEM_URL
        else:
            continue
        records.append({
            "event_id": f"{_event_id(row.season, week)}-{suffix}",
            "season": int(row.season),
            "week": week,
            "kind": "administrative",
            "method": season_policy(row.season).method,
            "mode": mode,
            "tie_policy": season_policy(row.season).tie_policy,
            "mode_verified": True,
            "score_weeks": score_weeks,
            "historical_score_window": "",
            "vote_weeks": "1" if row.season == 18 and suffix == "PRE" else "",
            "vote_scope": "excluded",
            "n_candidates": 1,
            "candidate_ids": row.contestant_id,
            "k_eliminated": int(suffix == "PRE"),
            "eliminated_ids": row.contestant_id,
            "eliminated_names": row.celebrity_name,
            "finalist_names": "",
            "auto_eliminated_id": "",
            "judge_eliminated_id": "",
            "judge_saved_id": "",
            "verified": True,
            "in_validation": False,
            "likelihood_one": True,
            "evidence_status": "eligibility_only",
            "source_url": event_source,
            "notes": note,
        })
    return pd.DataFrame(records).sort_values(
        ["season", "week", "event_id"]
    ).reset_index(drop=True)


def settlement_events(events: pd.DataFrame) -> pd.DataFrame:
    """One model state per scored week, with administrative records kept separately."""
    return events[events.kind.ne("administrative")].reset_index(drop=True)


def event_score_totals(panel: pd.DataFrame, event: pd.Series) -> pd.DataFrame:
    """Window-level judge scores on exactly the eligible lineup."""
    weeks = [int(w) for w in str(event.score_weeks).split("+") if w]
    ids = str(event.candidate_ids).split("|")
    window = panel[
        panel.season.eq(event.season)
        & panel.week.isin(weeks)
        & panel.contestant_id.isin(ids)
    ]
    totals = window.groupby("contestant_id")["judge_total"].agg(
        ["sum", "size"]
    ).reindex(ids)
    if totals["size"].isna().any() or not totals["size"].eq(len(weeks)).all():
        raise ValueError(
            f"Each candidate must have one score record in every week of "
            f"{event.event_id}: {weeks}"
        )
    values = totals["sum"].rename("judge_total").reset_index()
    values["judge_share"] = values.judge_total / values.judge_total.sum()
    return values
