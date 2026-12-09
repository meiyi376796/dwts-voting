"""Input schema and shared column definitions."""

from collections.abc import Iterable

BASE_COLUMNS = [
    "celebrity_name",
    "ballroom_partner",
    "celebrity_industry",
    "celebrity_homestate",
    "celebrity_homecountry/region",
    "celebrity_age_during_season",
    "season",
    "results",
    "placement",
]
WEEKS = tuple(range(1, 12))
JUDGES = tuple(range(1, 5))
SCORE_COLUMNS = [f"week{week}_judge{judge}_score" for week in WEEKS for judge in JUDGES]
REQUIRED_COLUMNS = BASE_COLUMNS + SCORE_COLUMNS


def score_columns(week: int) -> list[str]:
    """Return the ordered judge-score columns for one week."""
    if week not in WEEKS:
        raise ValueError(f"Unsupported week: {week}")
    return [f"week{week}_judge{judge}_score" for judge in JUDGES]


def validate_schema(columns: Iterable[str]) -> None:
    """Raise a clear error when required raw-data columns are absent."""
    missing = sorted(set(REQUIRED_COLUMNS).difference(columns))
    if missing:
        raise ValueError(
            f"Raw data is missing {len(missing)} required columns: {missing}"
        )
