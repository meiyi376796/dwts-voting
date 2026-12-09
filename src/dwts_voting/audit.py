"""Audits distinguish genuine data issues from documented zero/missing semantics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocess import ProcessedData
from .schemas import BASE_COLUMNS, SCORE_COLUMNS, WEEKS, score_columns


def audit_data(
    raw: pd.DataFrame, processed: ProcessedData
) -> tuple[dict, pd.DataFrame]:
    """Summarise data quality and return row-level anomaly records."""
    numeric_scores = raw[SCORE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    scores = numeric_scores.to_numpy(dtype=float)
    finite = np.isfinite(scores)
    contestants = processed.contestants
    panel = processed.panel
    anomalies = []

    for idx, row in raw.iterrows():
        for week in WEEKS:
            for judge, column in enumerate(score_columns(week), start=1):
                value = numeric_scores.loc[idx, column]
                if pd.notna(value) and value > 10:
                    anomalies.append(
                        {
                            "type": "score_above_10",
                            "source_row": idx + 2,
                            "season": int(row["season"]),
                            "celebrity_name": contestants.loc[idx, "celebrity_name"],
                            "week": week,
                            "judge": judge,
                            "value": float(value),
                            "handling": "retained; scores above 10 are valid",
                        }
                    )
                if pd.notna(value) and value < 0:
                    anomalies.append(
                        {
                            "type": "negative_score",
                            "source_row": idx + 2,
                            "season": int(row["season"]),
                            "celebrity_name": contestants.loc[idx, "celebrity_name"],
                            "week": week,
                            "judge": judge,
                            "value": float(value),
                            "handling": "requires manual review",
                        }
                    )

    active_keys = set(zip(panel.contestant_id, panel.week))
    for _, row in contestants.loc[contestants.elimination_week.notna()].iterrows():
        key = (row.contestant_id, int(row.elimination_week))
        if key not in active_keys:
            anomalies.append(
                {
                    "type": "elimination_week_without_scores",
                    "source_row": int(row.source_row),
                    "season": int(row.season),
                    "celebrity_name": row.celebrity_name,
                    "week": int(row.elimination_week),
                    "judge": pd.NA,
                    "value": pd.NA,
                    "handling": (
                        "kept as result anomaly; no active panel row fabricated"
                    ),
                }
            )

    anomaly_table = pd.DataFrame(anomalies)
    summary = {
        "raw": {
            "rows": int(len(raw)),
            "columns": int(len(raw.columns)),
            "seasons": int(raw.season.nunique()),
            "full_row_duplicates": int(raw.duplicated().sum()),
            "raw_season_name_duplicates": int(
                raw.duplicated(["season", "celebrity_name"]).sum()
            ),
            "missing_base_fields": {
                column: int(raw[column].isna().sum()) for column in BASE_COLUMNS
            },
            "names_normalised": int(processed.identity_map.name_modified.sum()),
            "industries_normalised": int(
                processed.identity_map.industry_modified.sum()
            ),
        },
        "scores": {
            "cells_total": int(scores.size),
            "cells_nonmissing": int(finite.sum()),
            "cells_missing": int((~finite).sum()),
            "cells_zero": int(np.nansum(scores == 0)),
            "cells_above_10": int(np.nansum(scores > 10)),
            "cells_negative": int(np.nansum(scores < 0)),
            "minimum": float(np.nanmin(scores)),
            "maximum": float(np.nanmax(scores)),
            "zero_semantics": (
                "post-elimination/non-participation marker; excluded from active panel"
            ),
        },
        "processed": {
            "contestants": int(len(contestants)),
            "active_contestant_weeks": int(len(panel)),
            "active_season_weeks": int(
                processed.events.kind.ne("administrative").sum()
            ),
            "elimination_records": int(contestants.elimination_week.notna().sum()),
            "withdrawals": int(contestants.is_withdrew.sum()),
            "finalists": int(contestants.is_finalist.sum()),
            "settlement_events": int(
                processed.events.kind.ne("administrative").sum()
            ),
            "administrative_records": int(
                processed.events.kind.eq("administrative").sum()
            ),
            "ordinary_elimination_weeks": int(
                processed.events.kind.eq("elimination").sum()
            ),
            "multiple_elimination_weeks": int(
                (
                    processed.events.kind.isin(["elimination", "finale_staged"])
                    & processed.events.k_eliminated.gt(1)
                ).sum()
            ),
            "no_elimination_weeks": int(processed.events.kind.eq("none").sum()),
            "finale_weeks": int(
                processed.events.kind.isin(["finale", "finale_staged"]).sum()
            ),
            "descriptive_only_events": int(processed.events.likelihood_one.sum()),
        },
        "anomalies": {
            "count": int(len(anomaly_table)),
            "score_above_10_retained": int(np.nansum(scores > 10)),
            "elimination_week_without_scores": (
                int((anomaly_table.type == "elimination_week_without_scores").sum())
                if len(anomaly_table)
                else 0
            ),
        },
    }
    return summary, anomaly_table


def write_audit(summary: dict, anomalies: pd.DataFrame, directory: str | Path) -> None:
    """Write machine-readable, tabular and Markdown audit outputs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    anomalies.to_csv(directory / "anomalies.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# Data audit (generated)",
        "",
        "This file is generated by `audit.py`; do not edit it manually.",
        "",
        "## Raw data",
        f"- Rows: {summary['raw']['rows']}; seasons: {summary['raw']['seasons']}.",
        f"- Full-row duplicates: {summary['raw']['full_row_duplicates']}.",
        f"- Non-missing score cells: {summary['scores']['cells_nonmissing']}.",
        "- Zero score cells excluded from active weeks: "
        f"{summary['scores']['cells_zero']}.",
        "- Scores above 10 retained under the bonus-point rule: "
        f"{summary['scores']['cells_above_10']}.",
        "",
        "## Processed data",
        "- Active contestant-week rows: "
        f"{summary['processed']['active_contestant_weeks']}.",
        f"- Active season-week events: {summary['processed']['active_season_weeks']}.",
        f"- Withdrawals: {summary['processed']['withdrawals']}; "
        f"finale weeks: {summary['processed']['finale_weeks']}.",
        "- Elimination labels without scores in that week: "
        f"{summary['anomalies']['elimination_week_without_scores']}.",
        "",
        "See `anomalies.csv` for row-level flags. No raw values are overwritten.",
    ]
    (directory / "data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
