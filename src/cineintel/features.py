import pandas as pd

from cineintel.analytics import _genre_rows, _with_observation_window

EXPOSURE_PREFIX = "exposed_"
CONTROL_COLUMNS = [
    "early_ratings",
    "early_active_days",
    "early_recency_days",
    "ratings_per_active_day",
    "early_distinct_movies",
    "early_distinct_genres",
    "early_mean_rating",
    "early_rating_sd",
    "single_session",
]


def user_features(enriched: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    staged = _with_observation_window(enriched, window_days)
    early = staged[staged["inside_observation_window"]]
    if early.empty:
        raise ValueError("no ratings fall inside the observation window")

    first_rating = early.groupby("userId")["rated_at"].transform("min")
    early = early.assign(day=(early["rated_at"] - first_rating).dt.days)

    frame = early.groupby("userId").agg(
        early_ratings=("movieId", "size"),
        early_distinct_movies=("movieId", "nunique"),
        early_active_days=("rated_at", lambda values: values.dt.normalize().nunique()),
        early_span_days=("day", "max"),
        early_mean_rating=("rating", "mean"),
        early_rating_sd=("rating", "std"),
    )
    frame["early_rating_sd"] = frame["early_rating_sd"].fillna(0.0)
    frame["early_recency_days"] = window_days - frame["early_span_days"]
    frame["ratings_per_active_day"] = frame["early_ratings"] / frame["early_active_days"]
    frame["single_session"] = (frame["early_active_days"] == 1).astype(int)

    exposures = _genre_rows(early)[["userId", "genre"]].drop_duplicates()
    exposures = exposures[exposures["genre"] != "(no genres listed)"]
    frame["early_distinct_genres"] = (
        exposures.groupby("userId").size().reindex(frame.index).fillna(0).astype(int)
    )

    wide = (
        exposures.assign(exposed=1)
        .pivot_table(index="userId", columns="genre", values="exposed", fill_value=0)
        .reindex(frame.index)
        .fillna(0)
        .astype(int)
    )
    wide.columns = [f"{EXPOSURE_PREFIX}{_safe_name(name)}" for name in wide.columns]

    active_later = set(staged.loc[~staged["inside_observation_window"], "userId"])
    frame["active_after_window"] = frame.index.isin(active_later).astype(int)

    result = frame.join(wide).reset_index()
    ordered = (
        ["userId"]
        + CONTROL_COLUMNS
        + sorted(column for column in result.columns if column.startswith(EXPOSURE_PREFIX))
        + ["active_after_window"]
    )
    return result[ordered]


def exposure_columns(features: pd.DataFrame) -> list[str]:
    return sorted(column for column in features.columns if column.startswith(EXPOSURE_PREFIX))


def _safe_name(genre: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in genre).strip("_")
