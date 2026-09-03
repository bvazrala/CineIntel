import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cineintel.analytics import (
    dataset_summary,
    early_mention_share,
    genre_reach_lift_diagnostic,
    genre_retention_proxy,
    genre_stage_summary,
    genre_summary,
    movie_popularity,
    user_activity,
    yearly_activity,
)
from cineintel.data import load_movielens, prepare_ratings, save_processed_ratings
from cineintel.paths import MOVIELENS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR


def run_eda(
    data_dir: Path = MOVIELENS_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    window_days: int = 30,
) -> dict[str, object]:
    data = load_movielens(data_dir)
    enriched = prepare_ratings(data)
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    save_processed_ratings(enriched, processed_dir / "ratings_enriched.csv")

    retention, baseline = genre_retention_proxy(enriched, window_days)
    stage_summary = genre_stage_summary(enriched, window_days)
    reach_lift, reach_fit = genre_reach_lift_diagnostic(
        retention,
        int(enriched["userId"].nunique()),
    )
    tables = {
        "genre_summary": genre_summary(enriched),
        "genre_stage_summary": stage_summary,
        "genre_retention_proxy": retention,
        "movie_popularity": movie_popularity(enriched),
        "user_activity": user_activity(enriched),
        "yearly_activity": yearly_activity(enriched),
        "genre_reach_lift_diagnostic": reach_lift,
    }
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)

    summary = dataset_summary(data, enriched)
    summary["observation_window_days"] = window_days
    summary["baseline_hold_rate_proxy"] = round(baseline, 4)
    summary["early_mention_share"] = round(early_mention_share(stage_summary), 4)
    summary["reach_lift_genres"] = reach_fit["genres"]
    summary["reach_lift_correlation"] = round(reach_fit["correlation"], 3)
    summary["reach_lift_r_squared"] = round(reach_fit["r_squared"], 3)
    (reports_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    _plot_rating_distribution(enriched, figures_dir / "rating_distribution.png")
    _plot_top_genres(tables["genre_summary"], figures_dir / "top_genres.png")
    _plot_yearly_activity(tables["yearly_activity"], figures_dir / "yearly_activity.png")
    _plot_genre_shift(tables["genre_stage_summary"], figures_dir / "genre_share_shift.png")
    _plot_retention_proxy(
        retention,
        baseline,
        figures_dir / "genre_hold_rate_proxy.png",
    )
    _plot_reach_vs_lift(reach_lift, reach_fit, figures_dir / "genre_reach_vs_lift.png")
    return summary


def _plot_rating_distribution(enriched: pd.DataFrame, output_path: Path) -> None:
    counts = enriched["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(counts.index.astype(str), counts.values, color="#355C7D")
    ax.set(title="MovieLens rating distribution", xlabel="Rating", ylabel="Number of ratings")
    _finish_plot(fig, ax, output_path)


def _plot_top_genres(table: pd.DataFrame, output_path: Path) -> None:
    top = table.head(10).sort_values("rating_count")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(top["genre"], top["rating_count"], color="#6C5B7B")
    ax.set(title="Most-rated genres", xlabel="Rating-genre mentions", ylabel="")
    _finish_plot(fig, ax, output_path)


def _plot_yearly_activity(table: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(table["year"], table["rating_count"], color="#C06C84", linewidth=2.2)
    ax.set(title="Rating activity over time", xlabel="Year", ylabel="Number of ratings")
    _finish_plot(fig, ax, output_path)


def _plot_genre_shift(table: pd.DataFrame, output_path: Path) -> None:
    plotted = table[table["genre"] != "(no genres listed)"].sort_values(
        "later_minus_early_pp"
    )
    colors = ["#355C7D" if value >= 0 else "#C06C84" for value in plotted["later_minus_early_pp"]]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.barh(plotted["genre"], plotted["later_minus_early_pp"], color=colors)
    ax.axvline(0, color="#2F3542", linewidth=1)
    ax.set(
        title="Genre mix shifts after the 30-day observation window",
        xlabel="Later share minus early share (percentage points)",
        ylabel="",
    )
    _finish_plot(fig, ax, output_path)


def _plot_retention_proxy(table: pd.DataFrame, baseline: float, output_path: Path) -> None:
    minimum_exposure = max(10, int(table["exposed_users"].max() * 0.05))
    plotted = table[table["exposed_users"] >= minimum_exposure].sort_values("hold_rate_proxy")
    rates = plotted["hold_rate_proxy"] * 100
    errors = [
        (plotted["hold_rate_proxy"] - plotted["ci_lower"]) * 100,
        (plotted["ci_upper"] - plotted["hold_rate_proxy"]) * 100,
    ]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.errorbar(
        rates,
        plotted["genre"],
        xerr=errors,
        fmt="o",
        color="#F67280",
        ecolor="#C06C84",
        capsize=3,
    )
    ax.axvline(baseline * 100, color="#2F3542", linestyle="--", linewidth=1.5, label="All users")
    ax.set(
        title="Continued activity after the 30-day observation window",
        xlabel="Users active later (%)",
        ylabel="",
    )
    ax.legend(frameon=False)
    _finish_plot(fig, ax, output_path)


def _plot_reach_vs_lift(
    table: pd.DataFrame,
    fit: dict[str, float],
    output_path: Path,
) -> None:
    labelled = {"Film-Noir": (11, 2), "Documentary": (11, -12), "Drama": (-44, 12), "Comedy": (-46, -32)}
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(table["reach_percent"], table["lift_vs_all_users_pp"], color="#6C5B7B", s=46, zorder=3)
    ax.margins(x=0.10, y=0.16)

    line_x = [table["reach_percent"].min(), table["reach_percent"].max()]
    line_y = [fit["intercept_pp"] + fit["slope_pp_per_reach_point"] * value for value in line_x]
    ax.plot(line_x, line_y, color="#C06C84", linewidth=1.8, zorder=2)
    ax.axhline(0, color="#2F3542", linewidth=1, zorder=1)

    for genre, offset in labelled.items():
        match = table[table["genre"] == genre]
        if match.empty:
            continue
        row = match.iloc[0]
        ax.annotate(
            genre.replace("-", " "),
            (row["reach_percent"], row["lift_vs_all_users_pp"]),
            textcoords="offset points",
            xytext=offset,
            fontsize=9,
            color="#2F3542",
        )

    ax.set(
        title="Genre reach against continued activity lift",
        xlabel="Share of users exposed during the observation window (%)",
        ylabel="Lift above the overall baseline (percentage points)",
    )
    ax.text(
        0.5,
        -0.20,
        f"Descriptive genre level diagnostic across {fit['genres']} observations. Not a user level or causal model.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8.5,
        color="#5A6472",
    )
    _finish_plot(fig, ax, output_path)


def _finish_plot(fig: plt.Figure, ax: plt.Axes, output_path: Path) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
