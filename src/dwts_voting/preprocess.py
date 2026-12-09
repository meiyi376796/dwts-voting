"""Deterministic, non-destructive transformation of the raw contestant table."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .events import build_event_table
from .rules import rule_for_season
from .schemas import SCORE_COLUMNS, WEEKS, score_columns, validate_schema


@dataclass(frozen=True)
class ProcessedData:
    """Deterministic contestant, weekly, event and identity-mapping tables."""

    contestants: pd.DataFrame
    panel: pd.DataFrame
    events: pd.DataFrame
    identity_map: pd.DataFrame


def clean_text(value: object) -> str:
    """Normalise Unicode and whitespace without changing source data."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def clean_industry(value: object) -> str:
    """Normalise industry labels, merging known case variants."""
    value = clean_text(value)
    if value.casefold() == "social media personality":
        return "Social Media Personality"
    return value


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV and validate its required schema."""
    raw = pd.read_csv(path)
    validate_schema(raw.columns)
    return raw


def _build_identity_map(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the row-level record of original and cleaned identity fields."""
    records = []
    for idx, row in raw.iterrows():
        original_name = str(row["celebrity_name"])
        original_industry = str(row["celebrity_industry"])
        clean_name = clean_text(original_name)
        cleaned_industry = clean_industry(original_industry)
        records.append(
            {
                "source_row": idx + 2,
                "season": int(row["season"]),
                "original_name": original_name,
                "clean_name": clean_name,
                "original_industry": original_industry,
                "clean_industry": cleaned_industry,
                "name_modified": original_name != clean_name,
                "industry_modified": original_industry != cleaned_industry,
            }
        )
    return pd.DataFrame(records)


def build_contestants(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build contestant identities and season-level metadata from raw rows."""
    identity = _build_identity_map(raw)
    contestants = pd.DataFrame(
        {
            "source_row": raw.index + 2,
            "season": raw["season"].astype(int),
            "celebrity_name": raw["celebrity_name"].map(clean_text),
            "ballroom_partner": raw["ballroom_partner"].map(clean_text),
            "industry_original": raw["celebrity_industry"].astype(str),
            "industry": raw["celebrity_industry"].map(clean_industry),
            "homestate": raw["celebrity_homestate"].map(clean_text).replace("", pd.NA),
            "homecountry_region": raw["celebrity_homecountry/region"].map(clean_text),
            "age": raw["celebrity_age_during_season"].astype(int),
            "results": raw["results"].map(clean_text),
            "placement": raw["placement"].astype(int),
        }
    )
    if contestants.duplicated(["season", "celebrity_name"]).any():
        duplicated = contestants.loc[
            contestants.duplicated(["season", "celebrity_name"], False),
            ["season", "celebrity_name"],
        ]
        raise ValueError(f"Name normalisation created duplicate keys:\n{duplicated}")
    contestants["contestant_number"] = contestants.groupby("season").cumcount() + 1
    contestants["contestant_id"] = contestants.apply(
        lambda row: f"S{row.season:02d}-C{row.contestant_number:03d}", axis=1
    )
    contestants["elimination_week"] = pd.to_numeric(
        contestants["results"].str.extract(r"Eliminated Week (\d+)", expand=False),
        errors="coerce",
    ).astype("Int64")
    contestants["is_withdrew"] = contestants["results"].eq("Withdrew")
    contestants["is_finalist"] = contestants["results"].str.contains(
        "Place", regex=False
    )
    contestants["actual_rule"] = contestants["season"].map(rule_for_season)
    return contestants, identity


def build_panel(contestants: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Construct active contestant-week rows from valid score cells."""
    numeric_scores = raw[SCORE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    records = []
    for idx, contestant in contestants.iterrows():
        for week in WEEKS:
            scores = numeric_scores.loc[idx, score_columns(week)]
            total = float(scores.fillna(0).sum())
            if total <= 0:
                continue
            valid_scores = [
                float(value) for value in scores if pd.notna(value) and value > 0
            ]
            elimination_week = contestant["elimination_week"]
            is_eliminated = bool(
                pd.notna(elimination_week) and int(elimination_week) == week
            )
            records.append(
                {
                    "contestant_id": contestant["contestant_id"],
                    "season": int(contestant["season"]),
                    "week": week,
                    "celebrity_name": contestant["celebrity_name"],
                    "ballroom_partner": contestant["ballroom_partner"],
                    "industry": contestant["industry"],
                    "age": int(contestant["age"]),
                    "placement": int(contestant["placement"]),
                    "results": contestant["results"],
                    "elimination_week": elimination_week,
                    "is_eliminated": is_eliminated,
                    "is_withdrew": bool(contestant["is_withdrew"]),
                    "is_finalist": bool(contestant["is_finalist"]),
                    "judge_scores_json": json.dumps(valid_scores, ensure_ascii=False),
                    "num_judges": len(valid_scores),
                    "judge_total": total,
                    "judge_avg": float(np.mean(valid_scores)),
                }
            )
    panel = (
        pd.DataFrame(records)
        .sort_values(["season", "week", "contestant_id"])
        .reset_index(drop=True)
    )
    keys = ["season", "week"]
    judge_totals = panel.groupby(keys)["judge_total"].transform("sum")
    panel["judge_share"] = panel["judge_total"] / judge_totals
    max_week = panel.groupby("season")["week"].max()
    panel["is_finale_week"] = [
        week == max_week.loc[season] for season, week in zip(panel.season, panel.week)
    ]
    return panel


def preprocess(raw: pd.DataFrame) -> ProcessedData:
    """Build all analysis tables without modifying the supplied raw DataFrame."""
    raw = raw.reset_index(drop=True)
    contestants, identity = build_contestants(raw)
    panel = build_panel(contestants, raw)
    last_active = panel.groupby("contestant_id")["week"].max()
    contestants["last_active_week"] = (
        contestants["contestant_id"].map(last_active).astype("Int64")
    )
    events = build_event_table(panel, contestants)
    return ProcessedData(
        contestants=contestants, panel=panel, events=events, identity_map=identity
    )
