"""Genre level content economics.

The question is how a studio should split a fixed content budget across genres.
This module answers it with one ratio: attention bought per dollar spent.

Method. A film that carries three genre labels contributes one third of its
ratings and one third of its production budget to each of those genres. That
keeps the numerator and the denominator on the same footing, so the ratio is
well defined. Films with no observed budget are dropped from both sides of the
ratio, and the coverage rate is reported.

Licensing cost is not production budget. The module treats licensing cost as
lambda times production budget and sweeps lambda across a plausible range.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cineintel.data import load_movielens, prepare_ratings
from cineintel.paths import MOVIELENS_DIR, REPORTS_DIR
from cineintel.tmdb_fetch import TMDB_CATALOG_PATH, load_catalog

DEFAULT_LAMBDAS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
DEFAULT_BUDGET_USD = 100_000_000.0
DEFAULT_CAP = 0.25
NO_GENRE_LABEL = "(no genres listed)"

ALLOCATION_RULES = ("even", "cost_proportional", "evidence_weighted", "unconstrained")


@dataclass(frozen=True)
class CoverageReport:
    films_total: int
    films_with_budget: int
    attention_total: float
    attention_with_budget: float

    @property
    def film_coverage(self) -> float:
        return self.films_with_budget / max(self.films_total, 1)

    @property
    def attention_coverage(self) -> float:
        return self.attention_with_budget / max(self.attention_total, 1.0)

    def as_dict(self) -> dict[str, float]:
        return {
            "films_total": self.films_total,
            "films_with_budget": self.films_with_budget,
            "film_coverage": round(self.film_coverage, 4),
            "attention_total": round(self.attention_total, 1),
            "attention_with_budget": round(self.attention_with_budget, 1),
            "attention_coverage": round(self.attention_coverage, 4),
        }


def build_film_economics(
    enriched: pd.DataFrame,
    catalog: pd.DataFrame,
    genre_source: str = "movielens",
    drop_unlabeled: bool = True,
) -> pd.DataFrame:
    """One row per film with its genre list, attention, and usable budget.

    A budget of zero in TMDB means the value was never entered. It does not
    mean the film was free to make. Zero is recoded as missing.
    """
    if genre_source not in {"movielens", "tmdb"}:
        raise ValueError("genre_source must be 'movielens' or 'tmdb'")

    attention = (
        enriched.groupby(["movieId", "title", "genres"], as_index=False)
        .agg(rating_count=("rating", "size"), mean_rating=("rating", "mean"))
    )

    columns = ["movieId", "budget", "revenue", "popularity", "tmdb_genres", "tmdb_status"]
    available = [name for name in columns if name in catalog.columns]
    films = attention.merge(
        catalog[available].drop_duplicates("movieId"),
        on="movieId",
        how="left",
        validate="one_to_one",
    )

    label_column = "genres" if genre_source == "movielens" else "tmdb_genres"
    labels = films[label_column].fillna("").astype(str)
    films["genre_list"] = labels.str.split("|")
    films["genre_list"] = films["genre_list"].apply(
        lambda values: [value.strip() for value in values if value.strip()]
    )
    if drop_unlabeled:
        films["genre_list"] = films["genre_list"].apply(
            lambda values: [value for value in values if value != NO_GENRE_LABEL]
        )
    films["n_genres"] = films["genre_list"].apply(len)
    films = films[films["n_genres"] > 0].reset_index(drop=True)

    budget = pd.to_numeric(films.get("budget"), errors="coerce")
    films["budget_usd"] = budget.where(budget > 0)
    films["has_budget"] = films["budget_usd"].notna()
    return films


def coverage_report(films: pd.DataFrame) -> CoverageReport:
    return CoverageReport(
        films_total=int(len(films)),
        films_with_budget=int(films["has_budget"].sum()),
        attention_total=float(films["rating_count"].sum()),
        attention_with_budget=float(films.loc[films["has_budget"], "rating_count"].sum()),
    )


def fractional_attribution(films: pd.DataFrame) -> pd.DataFrame:
    """Split each film's ratings and budget evenly across its genre labels.

    Both sides of the ratio are summed over the same films, so a genre is never
    credited with attention whose cost is unknown.
    """
    priced = films[films["has_budget"]].copy()
    priced["attention_share"] = priced["rating_count"] / priced["n_genres"]
    priced["budget_share"] = priced["budget_usd"] / priced["n_genres"]

    exploded = priced.explode("genre_list", ignore_index=True).rename(
        columns={"genre_list": "genre"}
    )
    table = (
        exploded.groupby("genre", as_index=False)
        .agg(
            films_priced=("movieId", "nunique"),
            attention_units=("attention_share", "sum"),
            fractional_budget_usd=("budget_share", "sum"),
            mean_rating=("mean_rating", "mean"),
        )
    )

    all_films = films.explode("genre_list", ignore_index=True).rename(
        columns={"genre_list": "genre"}
    )
    totals = all_films.groupby("genre", as_index=False).agg(films_total=("movieId", "nunique"))
    table = table.merge(totals, on="genre", how="left")
    table["budget_coverage"] = table["films_priced"] / table["films_total"]

    table["attention_share_of_total"] = (
        table["attention_units"] / table["attention_units"].sum()
    )
    table["budget_share_of_total"] = (
        table["fractional_budget_usd"] / table["fractional_budget_usd"].sum()
    )
    table["mean_budget_usd"] = table["fractional_budget_usd"] / table["films_priced"]
    return table.sort_values("attention_units", ascending=False).reset_index(drop=True)


def attention_per_dollar(
    table: pd.DataFrame,
    licensing_rate: float = 0.15,
    min_films: int = 10,
) -> pd.DataFrame:
    """Rank genres by attention units bought per million dollars of licensing.

    Genres backed by fewer than min_films priced titles are kept in the table
    but flagged, because a thin denominator makes the ratio unstable.
    """
    if licensing_rate <= 0:
        raise ValueError("licensing_rate must be positive")

    ranked = table.copy()
    ranked["licensing_cost_usd"] = ranked["fractional_budget_usd"] * licensing_rate
    ranked["panel_attention_per_million_usd"] = ranked["attention_units"] / (
        ranked["licensing_cost_usd"] / 1_000_000
    )
    ranked["attention_per_million_usd"] = ranked["panel_attention_per_million_usd"]

    catalog_yield = ranked["attention_units"].sum() / ranked["licensing_cost_usd"].sum()
    ranked["yield_index"] = (
        ranked["attention_per_million_usd"] / (catalog_yield * 1_000_000) * 100
    )
    ranked["thin_evidence"] = ranked["films_priced"] < min_films
    ranked = ranked.sort_values("attention_per_million_usd", ascending=False)
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked.reset_index(drop=True)


def _capped_proportional(weights: np.ndarray, cap: float) -> np.ndarray:
    """Shares proportional to weights, with no share above cap."""
    weights = np.asarray(weights, dtype=float)
    count = len(weights)
    if count == 0:
        return weights
    if cap * count < 1.0 - 1e-9:
        raise ValueError(f"A cap of {cap} cannot cover {count} genres")

    shares = np.zeros(count)
    free = np.ones(count, dtype=bool)
    remaining = 1.0
    for _ in range(count):
        pool = weights[free].sum()
        if pool <= 0:
            shares[free] = remaining / max(free.sum(), 1)
            break
        candidate = weights[free] / pool * remaining
        if candidate.max() <= cap + 1e-12:
            shares[free] = candidate
            break
        over = np.zeros(count, dtype=bool)
        over[np.where(free)[0][candidate > cap + 1e-12]] = True
        shares[over] = cap
        remaining -= cap * over.sum()
        free = free & ~over
        if not free.any():
            break
    return shares


def allocation_shares(
    ranked: pd.DataFrame,
    rule: str,
    cap: float = DEFAULT_CAP,
    exclude_thin: bool = True,
) -> pd.Series:
    """Return the budget share for every genre under one allocation rule."""
    if rule not in ALLOCATION_RULES:
        raise ValueError(f"rule must be one of {ALLOCATION_RULES}")

    eligible = ~ranked["thin_evidence"] if exclude_thin else pd.Series(True, index=ranked.index)
    if not eligible.any():
        eligible = pd.Series(True, index=ranked.index)

    shares = pd.Series(0.0, index=ranked.index)
    if rule == "even":
        shares[eligible] = 1.0 / int(eligible.sum())
    elif rule == "cost_proportional":
        weights = ranked.loc[eligible, "fractional_budget_usd"].to_numpy(dtype=float)
        shares[eligible] = weights / weights.sum()
    elif rule == "evidence_weighted":
        weights = ranked.loc[eligible, "attention_per_million_usd"].to_numpy(dtype=float)
        shares[eligible] = _capped_proportional(weights, cap)
    else:
        best = ranked.loc[eligible, "attention_per_million_usd"].idxmax()
        shares[best] = 1.0
    return shares


def compare_allocations(
    ranked: pd.DataFrame,
    budget_usd: float = DEFAULT_BUDGET_USD,
    cap: float = DEFAULT_CAP,
    exclude_thin: bool = True,
    panel_users: int = 610,
    audience: int = 10_000_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every allocation rule on attention bought for the same budget.

    Attention is measured in panel rating events. The panel holds 610 users, so
    the absolute count means little on its own. The scale factor projects the
    panel onto a stated audience. Every comparison between rules is a ratio, so
    the projection cancels out and the ranking does not depend on it.

    Returns the per rule summary and the per genre share table.
    """
    scale = audience / max(panel_users, 1)
    yields = ranked["attention_per_million_usd"].to_numpy(dtype=float)
    share_table = ranked[
        ["genre", "attention_per_million_usd", "yield_index", "thin_evidence"]
    ].copy()

    rows = []
    for rule in ALLOCATION_RULES:
        shares = allocation_shares(ranked, rule, cap=cap, exclude_thin=exclude_thin)
        share_table[f"share_{rule}"] = shares.to_numpy()
        attention = float((shares.to_numpy() * budget_usd / 1_000_000 * yields).sum())
        rows.append(
            {
                "rule": rule,
                "genres_funded": int((shares > 1e-9).sum()),
                "top_genre": ranked.loc[shares.idxmax(), "genre"],
                "top_genre_share": round(float(shares.max()), 4),
                "attention_units": attention,
                "attention_per_million_usd": attention / (budget_usd / 1_000_000),
                "projected_engagements": attention * scale,
                "cost_per_1k_engagements_usd": budget_usd / max(attention * scale / 1_000, 1e-9),
            }
        )

    summary = pd.DataFrame(rows)
    baseline = float(summary.loc[summary["rule"] == "even", "attention_units"].iloc[0])
    summary["lift_vs_even_pct"] = (summary["attention_units"] / baseline - 1) * 100
    summary["budget_to_match_even_usd"] = (
        budget_usd * baseline / summary["attention_units"]
    )
    summary["budget_released_usd"] = budget_usd - summary["budget_to_match_even_usd"]
    return summary, share_table


def licensing_rate_sweep(
    table: pd.DataFrame,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    budget_usd: float = DEFAULT_BUDGET_USD,
    cap: float = DEFAULT_CAP,
    min_films: int = 10,
) -> pd.DataFrame:
    """Re-rank and re-allocate at every licensing rate.

    A uniform licensing rate scales every genre's cost by the same factor, so
    the ranking and the percentage gain hold across the sweep. Only the size of
    the prize moves. Reporting that is the point of the sweep.
    """
    rows = []
    for rate in lambdas:
        ranked = attention_per_dollar(table, licensing_rate=rate, min_films=min_films)
        summary, _ = compare_allocations(ranked, budget_usd=budget_usd, cap=cap)
        evidence = summary[summary["rule"] == "evidence_weighted"].iloc[0]
        even = summary[summary["rule"] == "even"].iloc[0]
        cost_proportional = summary[summary["rule"] == "cost_proportional"].iloc[0]
        top3 = ranked.head(3)["genre"].tolist()
        rows.append(
            {
                "licensing_rate": rate,
                "top_genre": ranked.iloc[0]["genre"],
                "top_3_genres": ", ".join(top3),
                "attention_even": even["attention_units"],
                "attention_cost_proportional": cost_proportional["attention_units"],
                "attention_evidence_weighted": evidence["attention_units"],
                "lift_vs_even_pct": evidence["lift_vs_even_pct"],
                "lift_vs_cost_proportional_pct": (
                    evidence["attention_units"] / cost_proportional["attention_units"] - 1
                )
                * 100,
                "budget_released_usd": evidence["budget_released_usd"],
            }
        )
    return pd.DataFrame(rows)


def bootstrap_rank_stability(
    films: pd.DataFrame,
    licensing_rate: float = 0.15,
    draws: int = 300,
    min_films: int = 10,
    seed: int = 7,
) -> pd.DataFrame:
    """Resample films to show how often each genre lands in the top three."""
    priced = films[films["has_budget"]].reset_index(drop=True)
    generator = np.random.default_rng(seed)
    tallies: dict[str, int] = {}
    positions: dict[str, list[int]] = {}

    for _ in range(draws):
        picks = generator.integers(0, len(priced), size=len(priced))
        sample = priced.iloc[picks].reset_index(drop=True)
        ranked = attention_per_dollar(
            fractional_attribution(sample), licensing_rate, min_films=min_films
        )
        eligible = ranked[~ranked["thin_evidence"]].reset_index(drop=True)
        for position, genre in enumerate(eligible["genre"].tolist(), start=1):
            positions.setdefault(genre, []).append(position)
            if position <= 3:
                tallies[genre] = tallies.get(genre, 0) + 1

    rows = [
        {
            "genre": genre,
            "top3_frequency": tallies.get(genre, 0) / draws,
            "median_rank": float(np.median(ranks)),
            "rank_p10": float(np.percentile(ranks, 10)),
            "rank_p90": float(np.percentile(ranks, 90)),
        }
        for genre, ranks in positions.items()
    ]
    return (
        pd.DataFrame(rows)
        .sort_values(["top3_frequency", "median_rank"], ascending=[False, True])
        .reset_index(drop=True)
    )


def run_economics(
    data_dir: Path = MOVIELENS_DIR,
    catalog_path: Path = TMDB_CATALOG_PATH,
    reports_dir: Path = REPORTS_DIR,
    licensing_rate: float = 0.15,
    budget_usd: float = DEFAULT_BUDGET_USD,
    cap: float = DEFAULT_CAP,
    min_films: int = 10,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    genre_source: str = "movielens",
    panel_users: int = 610,
    audience: int = 10_000_000,
    bootstrap: int = 0,
) -> dict[str, object]:
    """Run the whole economics pipeline and write tables, figures, and a summary."""
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    enriched = prepare_ratings(load_movielens(data_dir))
    catalog = load_catalog(catalog_path)
    films = build_film_economics(enriched, catalog, genre_source=genre_source)
    coverage = coverage_report(films)

    table = fractional_attribution(films)
    ranked = attention_per_dollar(table, licensing_rate, min_films=min_films)
    summary, shares = compare_allocations(
        ranked,
        budget_usd=budget_usd,
        cap=cap,
        panel_users=panel_users,
        audience=audience,
    )
    sweep = licensing_rate_sweep(
        table, lambdas=lambdas, budget_usd=budget_usd, cap=cap, min_films=min_films
    )

    outputs = {
        "economics_genre_ranking": ranked,
        "economics_allocation_summary": summary,
        "economics_allocation_shares": shares,
        "economics_licensing_sweep": sweep,
    }
    if bootstrap:
        outputs["economics_rank_stability"] = bootstrap_rank_stability(
            films, licensing_rate, draws=bootstrap, min_films=min_films
        )
    for name, frame in outputs.items():
        frame.to_csv(tables_dir / f"{name}.csv", index=False)

    _plot_attention_per_dollar(ranked, figures_dir / "attention_per_dollar.png")
    _plot_allocation(shares, ranked, figures_dir / "allocation_comparison.png")
    _plot_sweep(sweep, figures_dir / "licensing_rate_sweep.png")

    evidence = summary[summary["rule"] == "evidence_weighted"].iloc[0]
    even_row = summary[summary["rule"] == "even"].iloc[0]
    eligible = ranked[~ranked["thin_evidence"]]
    result = {
        "licensing_rate": licensing_rate,
        "budget_usd": budget_usd,
        "cap": cap,
        "genre_source": genre_source,
        "coverage": coverage.as_dict(),
        "genres_ranked": int(len(ranked)),
        "genres_eligible": int(len(eligible)),
        "top_genre": eligible.iloc[0]["genre"],
        "top_3_genres": eligible.head(3)["genre"].tolist(),
        "bottom_genre": eligible.iloc[-1]["genre"],
        "yield_spread_ratio": round(
            float(
                eligible.iloc[0]["attention_per_million_usd"]
                / eligible.iloc[-1]["attention_per_million_usd"]
            ),
            2,
        ),
        "attention_even": round(
            float(summary.loc[summary["rule"] == "even", "attention_units"].iloc[0]), 1
        ),
        "attention_evidence_weighted": round(float(evidence["attention_units"]), 1),
        "top_yield_index": round(float(eligible.iloc[0]["yield_index"]), 1),
        "bottom_yield_index": round(float(eligible.iloc[-1]["yield_index"]), 1),
        "lift_vs_even_pct": round(float(evidence["lift_vs_even_pct"]), 1),
        "panel_users": panel_users,
        "projected_audience": audience,
        "cost_per_1k_engagements_even_usd": round(
            float(even_row["cost_per_1k_engagements_usd"]), 2
        ),
        "cost_per_1k_engagements_evidence_usd": round(
            float(evidence["cost_per_1k_engagements_usd"]), 2
        ),
        "budget_released_usd": round(float(evidence["budget_released_usd"]), 0),
        "ranking_stable_across_lambda": bool(sweep["top_genre"].nunique() == 1),
    }
    (reports_dir / "economics_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def _plot_attention_per_dollar(ranked: pd.DataFrame, output_path: Path) -> None:
    plotted = ranked[~ranked["thin_evidence"]].sort_values("yield_index")
    fig, ax = plt.subplots(figsize=(8, 6.4))
    colors = ["#355C7D" if value >= 100 else "#C06C84" for value in plotted["yield_index"]]
    ax.barh(plotted["genre"], plotted["yield_index"], color=colors)
    ax.axvline(100, color="#2F3542", linestyle="--", linewidth=1.4)
    ax.set(
        title="Attention bought per dollar of licensing (catalog average = 100)",
        xlabel="Yield index",
        ylabel="",
    )
    _finish_plot(fig, ax, output_path)


def _plot_allocation(shares: pd.DataFrame, ranked: pd.DataFrame, output_path: Path) -> None:
    plotted = shares[~shares["thin_evidence"]].head(12).iloc[::-1]
    positions = np.arange(len(plotted))
    height = 0.38
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.barh(
        positions + height / 2,
        plotted["share_evidence_weighted"] * 100,
        height=height,
        color="#355C7D",
        label="Evidence weighted",
    )
    ax.barh(
        positions - height / 2,
        plotted["share_even"] * 100,
        height=height,
        color="#C06C84",
        label="Even split",
    )
    ax.set_yticks(positions, plotted["genre"])
    ax.set(title="Where the budget goes", xlabel="Share of budget (%)", ylabel="")
    ax.legend(frameon=False)
    _finish_plot(fig, ax, output_path)


def _plot_sweep(sweep: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        sweep["licensing_rate"],
        sweep["attention_evidence_weighted"] / 1000,
        marker="o",
        color="#355C7D",
        label="Evidence weighted",
    )
    ax.plot(
        sweep["licensing_rate"],
        sweep["attention_even"] / 1000,
        marker="s",
        color="#C06C84",
        label="Even split",
    )
    ax.set(
        title="Attention bought at every licensing rate",
        xlabel="Licensing rate (share of production budget)",
        ylabel="Thousand rating events",
    )
    ax.legend(frameon=False)
    _finish_plot(fig, ax, output_path)


def _finish_plot(fig: plt.Figure, ax: plt.Axes, output_path: Path) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="cineintel.economics")
    parser.add_argument("--licensing-rate", type=float, default=0.15)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument("--cap", type=float, default=DEFAULT_CAP)
    parser.add_argument("--min-films", type=int, default=10)
    parser.add_argument("--genre-source", choices=["movielens", "tmdb"], default="movielens")
    parser.add_argument("--panel-users", type=int, default=610)
    parser.add_argument("--audience", type=int, default=10_000_000)
    parser.add_argument("--bootstrap", type=int, default=0)
    args = parser.parse_args(argv)

    result = run_economics(
        licensing_rate=args.licensing_rate,
        budget_usd=args.budget,
        cap=args.cap,
        min_films=args.min_films,
        genre_source=args.genre_source,
        panel_users=args.panel_users,
        audience=args.audience,
        bootstrap=args.bootstrap,
    )
    coverage = result["coverage"]
    print("Content economics")
    print(f"  budget coverage    {coverage['film_coverage']:.1%} of films")
    print(f"  attention coverage {coverage['attention_coverage']:.1%} of rating events")
    print(f"  genres ranked      {result['genres_eligible']} of {result['genres_ranked']}")
    print(f"  best value         {result['top_genre']}")
    print(f"  top three          {', '.join(result['top_3_genres'])}")
    print(f"  weakest value      {result['bottom_genre']}")
    print(f"  yield index        {result['top_yield_index']:.0f} best, "
          f"{result['bottom_yield_index']:.0f} weakest, catalog average 100")
    print(f"  yield spread       {result['yield_spread_ratio']}x top over bottom")
    print(f"  lift over even     {result['lift_vs_even_pct']:.1f}%")
    print(f"  budget released    ${result['budget_released_usd']:,.0f} of ${args.budget:,.0f}")
    print(f"  cost per 1k views  ${result['cost_per_1k_engagements_even_usd']:,.2f} even split, "
          f"${result['cost_per_1k_engagements_evidence_usd']:,.2f} evidence weighted")
    print(f"  ranking holds across every licensing rate: {result['ranking_stable_across_lambda']}")
    print("Tables in reports/tables, figures in reports/figures")


if __name__ == "__main__":
    main()
