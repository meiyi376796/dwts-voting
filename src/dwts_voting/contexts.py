"""Static per-event contexts and retained particle clouds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .events import event_score_totals, settlement_events
from .rules import judge_zscore


@dataclass
class EventContext:
    """Static inputs for one settlement event."""

    season: int
    week: int
    event_id: str
    kind: str
    method: str
    mode: str
    tie_policy: str
    verified: bool
    in_validation: bool
    likelihood_one: bool
    contestant_ids: list[str]
    names: list[str]
    judge_total: np.ndarray
    judge_share: np.ndarray
    judge_z: np.ndarray
    k_eliminated: int
    eliminated: tuple[int, ...]
    finale_order: tuple[int, ...]  # best -> worst, full lineup, for finales
    placements: dict[int, int]
    score_weeks: str
    vote_weeks: str = ""
    vote_scope: str = "weekly"
    evidence_status: str = "contest_schema"
    mixed_order: tuple[int, int, int] | None = None  # auto out, judge out, saved

    @property
    def n(self) -> int:
        """Number of candidates in the lineup."""
        return len(self.contestant_ids)

    @property
    def constrained(self) -> bool:
        """Whether the event constrains the vote shares."""
        return self.kind in ("elimination", "finale", "finale_staged") and not (
            self.likelihood_one
        )


@dataclass
class WeekSamples:
    """Retained per-event particle clouds for downstream questions."""

    context: EventContext
    prior: np.ndarray
    posterior: np.ndarray

    @property
    def contestant_ids(self) -> list[str]:
        """Candidate ids in lineup order."""
        return self.context.contestant_ids

    @property
    def judge_share(self) -> np.ndarray:
        """Judge share per candidate."""
        return self.context.judge_share

    @property
    def finale(self) -> bool:
        """Whether the event is a finale."""
        return self.context.kind in ("finale", "finale_staged")


def prepare_contexts(panel: pd.DataFrame, events: pd.DataFrame) -> list[EventContext]:
    """Join the event table with window-summed judge totals."""
    contexts: list[EventContext] = []
    for event in settlement_events(events).itertuples():
        ids = sorted(str(event.candidate_ids).split("|"))
        totals = event_score_totals(panel, event).set_index("contestant_id")
        judge_total = totals.loc[ids, "judge_total"].to_numpy(float)
        judge_share = totals.loc[ids, "judge_share"].to_numpy(float)
        week_rows = (
            panel[panel.season.eq(event.season) & panel.week.eq(event.week)]
            .set_index("contestant_id")
            .reindex(ids)
        )
        names = week_rows.celebrity_name.astype(str).tolist()
        placements = {
            i: int(p) for i, p in enumerate(week_rows.placement.to_numpy())
        }
        raw_eliminated = event.eliminated_ids
        eliminated_ids = (
            []
            if pd.isna(raw_eliminated) or not str(raw_eliminated).strip()
            else str(raw_eliminated).split("|")
        )
        eliminated = tuple(ids.index(e) for e in eliminated_ids)
        mixed_order = None
        if event.mode == "mixed":
            mixed_order = tuple(
                ids.index(cid)
                for cid in (
                    event.auto_eliminated_id,
                    event.judge_eliminated_id,
                    event.judge_saved_id,
                )
            )
        finale_order: tuple[int, ...] = ()
        if event.kind in ("finale", "finale_staged"):
            finale_order = tuple(
                sorted(range(len(ids)), key=lambda i: placements[i])
            )
        contexts.append(
            EventContext(
                season=int(event.season),
                week=int(event.week),
                event_id=str(event.event_id),
                kind=str(event.kind),
                method=str(event.method),
                mode=str(event.mode),
                tie_policy=str(event.tie_policy),
                verified=bool(event.verified),
                in_validation=bool(event.in_validation),
                likelihood_one=bool(event.likelihood_one),
                contestant_ids=ids,
                names=names,
                judge_total=judge_total,
                judge_share=judge_share,
                judge_z=judge_zscore(judge_total),
                k_eliminated=int(event.k_eliminated),
                eliminated=eliminated,
                finale_order=finale_order,
                placements=placements,
                score_weeks=str(event.score_weeks),
                vote_weeks=str(getattr(event, "vote_weeks", event.week)),
                vote_scope=str(getattr(event, "vote_scope", "weekly")),
                evidence_status=str(
                    getattr(event, "evidence_status", "contest_schema")
                ),
                mixed_order=mixed_order,
            )
        )
    return contexts
