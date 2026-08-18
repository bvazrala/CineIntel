import pytest

from cineintel.analytics import genre_retention_proxy, genre_stage_summary
from cineintel.data import prepare_ratings


def test_retention_proxy_uses_non_overlapping_window(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    result, baseline = genre_retention_proxy(enriched, window_days=30)
    by_genre = result.set_index("genre")

    assert baseline == pytest.approx(2 / 3)
    assert by_genre.loc["Drama", "exposed_users"] == 3
    assert by_genre.loc["Drama", "hold_rate_proxy"] == pytest.approx(2 / 3)
    assert by_genre.loc["Comedy", "hold_rate_proxy"] == 0.0


def test_stage_summary_separates_early_and_later_mentions(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    result = genre_stage_summary(enriched, window_days=30).set_index("genre")

    assert result.loc["Drama", "early_mentions"] == 3
    assert result.loc["Action", "later_mentions"] == 1
    assert result.loc["Thriller", "later_mentions"] == 1
