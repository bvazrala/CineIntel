from math import ceil, sqrt

import pandas as pd

from cineintel.data import MovieLensData


def dataset_summary(data: MovieLensData, enriched: pd.DataFrame) -> dict[str, object]:
    active_days = enriched.assign(active_day=enriched["rated_at"].dt.date).groupby("userId")[
        "active_day"
    ].nunique()
    user_rating_counts = enriched.groupby("userId").size()
    decile_size = max(1, ceil(len(user_rating_counts) * 0.10))
    top_decile_share = float(
        user_rating_counts.nlargest(decile_size).sum() / user_rating_counts.sum()
    )
    return {
        "ratings": int(len(enriched)),
        "users": int(enriched["userId"].nunique()),
        "catalog_movies": int(len(data.movies)),
        "rated_movies": int(enriched["movieId"].nunique()),
        "rating_start": enriched["rated_at"].min().date().isoformat(),
        "rating_end": enriched["rated_at"].max().date().isoformat(),
        "mean_rating": round(float(enriched["rating"].mean()), 3),
        "median_ratings_per_user": round(float(user_rating_counts.median()), 1),
        "mean_ratings_per_user": round(float(user_rating_counts.mean()), 1),
        "top_decile_share_of_ratings": round(top_decile_share, 4),
        "single_active_day_users": int((active_days == 1).sum()),
        "missing_tmdb_ids": int(data.links["tmdbId"].isna().sum()),
    }


def user_activity(enriched: pd.DataFrame) -> pd.DataFrame:
    return (
        enriched.groupby("userId")
        .agg(
            rating_count=("movieId", "size"),
            mean_rating=("rating", "mean"),
            first_rating=("rated_at", "min"),
            last_rating=("rated_at", "max"),
            active_days=("rated_at", lambda values: values.dt.normalize().nunique()),
        )
        .assign(activity_span_days=lambda frame: (frame["last_rating"] - frame["first_rating"]).dt.days)
        .reset_index()
    )


def yearly_activity(enriched: pd.DataFrame) -> pd.DataFrame:
    return (
        enriched.assign(year=enriched["rated_at"].dt.year)
        .groupby("year")
        .agg(
            rating_count=("movieId", "size"),
            active_users=("userId", "nunique"),
            mean_rating=("rating", "mean"),
        )
        .reset_index()
    )


def movie_popularity(enriched: pd.DataFrame) -> pd.DataFrame:
    return (
        enriched.groupby(["movieId", "title"], as_index=False)
        .agg(rating_count=("rating", "size"), mean_rating=("rating", "mean"))
        .sort_values(["rating_count", "mean_rating"], ascending=[False, False])
        .reset_index(drop=True)
    )


def genre_summary(enriched: pd.DataFrame) -> pd.DataFrame:
    rows = _genre_rows(enriched)
    result = (
        rows.groupby("genre", as_index=False)
        .agg(
            rating_count=("rating", "size"),
            unique_users=("userId", "nunique"),
            mean_rating=("rating", "mean"),
        )
        .sort_values("rating_count", ascending=False)
        .reset_index(drop=True)
    )
    result["share_of_genre_mentions"] = result["rating_count"] / result["rating_count"].sum()
    return result


def genre_stage_summary(enriched: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    staged = _with_observation_window(enriched, window_days)
    early = _genre_rows(staged[staged["inside_observation_window"]])
    later = _genre_rows(staged[~staged["inside_observation_window"]])

    early_counts = early.groupby("genre").size().rename("early_mentions")
    later_counts = later.groupby("genre").size().rename("later_mentions")
    result = pd.concat([early_counts, later_counts], axis=1).fillna(0).astype(int).reset_index()
    result["early_share"] = result["early_mentions"] / max(result["early_mentions"].sum(), 1)
    result["later_share"] = result["later_mentions"] / max(result["later_mentions"].sum(), 1)
    result["later_minus_early_pp"] = (result["later_share"] - result["early_share"]) * 100
    return result.sort_values("early_mentions", ascending=False).reset_index(drop=True)


def genre_retention_proxy(
    enriched: pd.DataFrame,
    window_days: int = 30,
) -> tuple[pd.DataFrame, float]:
    staged = _with_observation_window(enriched, window_days)
    retained_users = set(staged.loc[~staged["inside_observation_window"], "userId"])
    users = pd.DataFrame({"userId": sorted(staged["userId"].unique())})
    users["active_after_window"] = users["userId"].isin(retained_users)
    baseline = float(users["active_after_window"].mean())

    exposures = _genre_rows(staged[staged["inside_observation_window"]])[
        ["userId", "genre"]
    ].drop_duplicates()
    exposures = exposures.merge(users, on="userId", how="left", validate="many_to_one")
    result = (
        exposures.groupby("genre", as_index=False)
        .agg(
            exposed_users=("userId", "nunique"),
            active_after_window=("active_after_window", "sum"),
            hold_rate_proxy=("active_after_window", "mean"),
        )
        .sort_values("hold_rate_proxy", ascending=False)
        .reset_index(drop=True)
    )
    intervals = result.apply(
        lambda row: _wilson_interval(int(row["active_after_window"]), int(row["exposed_users"])),
        axis=1,
    )
    result[["ci_lower", "ci_upper"]] = pd.DataFrame(intervals.tolist(), index=result.index)
    result["lift_vs_all_users_pp"] = (result["hold_rate_proxy"] - baseline) * 100
    return result, baseline


def _with_observation_window(enriched: pd.DataFrame, window_days: int) -> pd.DataFrame:
    if window_days < 1:
        raise ValueError("window_days must be at least 1")
    staged = enriched.copy()
    first_rating = staged.groupby("userId")["rated_at"].transform("min")
    staged["inside_observation_window"] = staged["rated_at"] <= first_rating + pd.to_timedelta(
        window_days, unit="D"
    )
    return staged


def _genre_rows(enriched: pd.DataFrame) -> pd.DataFrame:
    rows = enriched.copy()
    rows["genre"] = rows["genres"].fillna("(no genres listed)").str.split("|")
    return rows.explode("genre", ignore_index=True)


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    rate = successes / total
    denominator = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denominator
    margin = z * sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total) / denominator
    return center - margin, center + margin


def early_mention_share(stage_summary: pd.DataFrame) -> float:
    early = int(stage_summary["early_mentions"].sum())
    later = int(stage_summary["later_mentions"].sum())
    total = early + later
    return float(early / total) if total else 0.0


def genre_reach_lift_diagnostic(
    retention: pd.DataFrame,
    total_users: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    labelled = retention[retention["genre"] != "(no genres listed)"].copy()
    if labelled.empty or total_users <= 0:
        raise ValueError("reach diagnostic needs labelled genres and a positive user count")

    labelled["reach_percent"] = labelled["exposed_users"] / total_users * 100
    reach = labelled["reach_percent"]
    lift = labelled["lift_vs_all_users_pp"]

    variance = float(reach.var())
    if variance == 0:
        raise ValueError("reach shows no variation across genres")

    slope = float(reach.cov(lift) / variance)
    intercept = float(lift.mean() - slope * reach.mean())
    correlation = float(reach.corr(lift))

    labelled["predicted_lift_from_reach_pp"] = intercept + slope * reach
    labelled["residual_lift_pp"] = lift - labelled["predicted_lift_from_reach_pp"]

    columns = [
        "genre",
        "exposed_users",
        "reach_percent",
        "hold_rate_proxy",
        "lift_vs_all_users_pp",
        "predicted_lift_from_reach_pp",
        "residual_lift_pp",
    ]
    result = labelled[columns].sort_values("reach_percent").reset_index(drop=True)
    fit = {
        "genres": int(len(labelled)),
        "correlation": correlation,
        "r_squared": correlation**2,
        "slope_pp_per_reach_point": slope,
        "intercept_pp": intercept,
    }
    return result, fit
