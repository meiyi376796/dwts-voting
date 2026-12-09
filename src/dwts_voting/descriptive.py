"""Basic descriptive tables; no modelling assumptions are introduced."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocess import ProcessedData


def descriptive_tables(data: ProcessedData) -> dict[str, pd.DataFrame]:
    """Build descriptive season, industry and weekly summary tables."""
    contestants, panel = data.contestants, data.panel
    season = (
        contestants.groupby("season")
        .agg(
            contestants=("contestant_id", "size"),
            mean_age=("age", "mean"),
            minimum_age=("age", "min"),
            maximum_age=("age", "max"),
            withdrawals=("is_withdrew", "sum"),
            actual_rule=("actual_rule", "first"),
        )
        .reset_index()
    )
    weeks = (
        panel.groupby("season")
        .agg(active_weeks=("week", "nunique"), last_week=("week", "max"))
        .reset_index()
    )
    season = season.merge(weeks, on="season", how="left", validate="one_to_one")

    industry = (
        contestants.groupby("industry")
        .agg(contestants=("contestant_id", "size"), mean_age=("age", "mean"))
        .reset_index()
    )
    industry["percentage"] = industry.contestants / industry.contestants.sum()
    industry = industry.sort_values("contestants", ascending=False).reset_index(
        drop=True
    )

    weekly = (
        panel.groupby(["season", "week"])
        .agg(
            n_active=("contestant_id", "size"),
            mean_judge_score=("judge_avg", "mean"),
            sd_judge_score=("judge_avg", "std"),
            minimum_judge_score=("judge_avg", "min"),
            maximum_judge_score=("judge_avg", "max"),
            eliminated=("is_eliminated", "sum"),
        )
        .reset_index()
    )
    weekly["sd_judge_score"] = weekly.sd_judge_score.fillna(0)

    age_bins = [0, 20, 30, 40, 50, 60, 70, np.inf]
    age_labels = ["<20", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
    # Contestant-level mean avoids overweighting contestants with longer runs.
    person_scores = panel.groupby("contestant_id").judge_avg.mean()
    person_age = contestants.set_index("contestant_id").age
    person = pd.DataFrame(
        {"age": person_age, "mean_judge_score": person_scores}
    ).dropna()
    person["age_group"] = pd.cut(
        person.age, bins=age_bins, labels=age_labels, right=False
    )
    age = (
        person.groupby("age_group", observed=False)
        .agg(
            contestants=("age", "size"),
            mean_judge_score=("mean_judge_score", "mean"),
        )
        .reset_index()
    )

    return {
        "season_summary": season,
        "industry_summary": industry,
        "weekly_score_summary": weekly,
        "age_summary": age,
    }
