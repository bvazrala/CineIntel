import numpy as np
import pandas as pd
import pytest

from cineintel.data import load_movielens, prepare_ratings
from cineintel.economics import (
    _capped_proportional,
    allocation_shares,
    attention_per_dollar,
    build_film_economics,
    compare_allocations,
    coverage_report,
    fractional_attribution,
    licensing_rate_sweep,
    run_economics,
)


@pytest.fixture
def catalog() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [1, 20_000_000, 60_000_000, 5.0, "Drama", "found"],
            [2, 0, 0, 3.0, "Comedy", "found"],
            [3, 80_000_000, 200_000_000, 9.0, "Action|Thriller", "found"],
        ],
        columns=["movieId", "budget", "revenue", "popularity", "tmdb_genres", "tmdb_status"],
    )


@pytest.fixture
def films(sample_data_dir, catalog) -> pd.DataFrame:
    enriched = prepare_ratings(load_movielens(sample_data_dir))
    return build_film_economics(enriched, catalog)


def test_zero_budget_is_treated_as_missing_not_free(films):
    comedy = films[films["movieId"] == 2].iloc[0]
    assert comedy["budget"] == 0
    assert pd.isna(comedy["budget_usd"])
    assert not comedy["has_budget"]


def test_coverage_is_reported_on_films_and_on_attention(films):
    report = coverage_report(films)
    assert report.films_total == 3
    assert report.films_with_budget == 2
    assert report.film_coverage == pytest.approx(2 / 3)
    assert 0 < report.attention_coverage <= 1


def test_attribution_splits_a_film_evenly_across_its_genres(films):
    table = fractional_attribution(films)
    action = table[table["genre"] == "Action"].iloc[0]
    thriller = table[table["genre"] == "Thriller"].iloc[0]
    assert action["fractional_budget_usd"] == pytest.approx(40_000_000)
    assert thriller["fractional_budget_usd"] == pytest.approx(40_000_000)
    assert action["attention_units"] == pytest.approx(thriller["attention_units"])


def test_attribution_conserves_both_totals(films):
    """Splitting must not create or destroy attention or budget."""
    table = fractional_attribution(films)
    priced = films[films["has_budget"]]
    assert table["attention_units"].sum() == pytest.approx(priced["rating_count"].sum())
    assert table["fractional_budget_usd"].sum() == pytest.approx(priced["budget_usd"].sum())


def test_unpriced_films_enter_neither_side_of_the_ratio(films):
    """A genre must never be credited with attention whose cost is unknown."""
    table = fractional_attribution(films)
    comedy = table[table["genre"] == "Comedy"]
    assert comedy.empty


def test_yield_index_is_centred_on_the_catalog_average(films):
    ranked = attention_per_dollar(fractional_attribution(films), 0.15, min_films=0)
    weights = ranked["licensing_cost_usd"]
    weighted = (ranked["yield_index"] * weights).sum() / weights.sum()
    assert weighted == pytest.approx(100.0)


def test_licensing_rate_scales_cost_but_not_the_ranking(films):
    table = fractional_attribution(films)
    cheap = attention_per_dollar(table, 0.10, min_films=0)
    dear = attention_per_dollar(table, 0.40, min_films=0)
    assert cheap["genre"].tolist() == dear["genre"].tolist()
    assert dear["licensing_cost_usd"].sum() == pytest.approx(
        cheap["licensing_cost_usd"].sum() * 4
    )
    assert cheap["yield_index"].tolist() == pytest.approx(dear["yield_index"].tolist())


def test_thin_genres_are_flagged_rather_than_silently_dropped(films):
    ranked = attention_per_dollar(fractional_attribution(films), 0.15, min_films=100)
    assert ranked["thin_evidence"].all()


def test_capped_shares_sum_to_one_and_respect_the_cap():
    shares = _capped_proportional(np.array([90.0, 5.0, 3.0, 2.0]), cap=0.25)
    assert shares.sum() == pytest.approx(1.0)
    assert shares.max() <= 0.25 + 1e-9
    assert (shares > 0).all()


def test_a_cap_too_small_to_cover_every_genre_is_rejected():
    with pytest.raises(ValueError, match="cannot cover"):
        _capped_proportional(np.ones(10), cap=0.05)


def test_every_allocation_rule_spends_the_whole_budget(films):
    ranked = attention_per_dollar(fractional_attribution(films), 0.15, min_films=0)
    for rule in ("even", "cost_proportional", "evidence_weighted", "unconstrained"):
        shares = allocation_shares(ranked, rule, cap=0.5)
        assert shares.sum() == pytest.approx(1.0)
        assert (shares >= 0).all()


def test_evidence_weighting_beats_the_naive_baselines(films):
    ranked = attention_per_dollar(fractional_attribution(films), 0.15, min_films=0)
    summary, _ = compare_allocations(ranked, budget_usd=100e6, cap=0.5)
    scores = summary.set_index("rule")["attention_units"]
    assert scores["evidence_weighted"] >= scores["even"]
    assert scores["evidence_weighted"] >= scores["cost_proportional"]
    assert scores["unconstrained"] >= scores["evidence_weighted"]


def test_the_percentage_gain_does_not_move_with_the_licensing_rate(films):
    """A uniform rate scales every genre alike, so only the prize size moves."""
    sweep = licensing_rate_sweep(
        fractional_attribution(films), lambdas=(0.05, 0.20, 0.50), budget_usd=100e6, cap=0.5
    )
    assert sweep["top_genre"].nunique() == 1
    assert sweep["lift_vs_even_pct"].std() == pytest.approx(0.0, abs=1e-9)
    assert sweep["attention_even"].is_monotonic_decreasing


def test_the_genre_source_can_be_switched_for_a_robustness_check(sample_data_dir, catalog):
    enriched = prepare_ratings(load_movielens(sample_data_dir))
    tmdb_films = build_film_economics(enriched, catalog, genre_source="tmdb")
    assert set(tmdb_films.loc[tmdb_films["movieId"] == 3, "genre_list"].iloc[0]) == {
        "Action",
        "Thriller",
    }


def test_an_unknown_genre_source_is_rejected(sample_data_dir, catalog):
    enriched = prepare_ratings(load_movielens(sample_data_dir))
    with pytest.raises(ValueError, match="genre_source"):
        build_film_economics(enriched, catalog, genre_source="imdb")


def test_the_pipeline_writes_every_table_and_figure(sample_data_dir, catalog, tmp_path):
    catalog_path = tmp_path / "tmdb_catalog.csv"
    catalog.to_csv(catalog_path, index=False)
    reports = tmp_path / "reports"
    result = run_economics(
        data_dir=sample_data_dir,
        catalog_path=catalog_path,
        reports_dir=reports,
        min_films=0,
        cap=0.5,
    )
    for name in (
        "economics_genre_ranking",
        "economics_allocation_summary",
        "economics_allocation_shares",
        "economics_licensing_sweep",
    ):
        assert (reports / "tables" / f"{name}.csv").exists()
    for name in (
        "attention_per_dollar",
        "allocation_comparison",
        "licensing_rate_sweep",
    ):
        assert (reports / "figures" / f"{name}.png").exists()
    assert (reports / "economics_summary.json").exists()
    assert result["lift_vs_even_pct"] >= 0
    assert result["ranking_stable_across_lambda"] is True
