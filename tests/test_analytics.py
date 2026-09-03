import pandas as pd
import pytest

from cineintel.analytics import (
    early_mention_share,
    genre_reach_lift_diagnostic,
    genre_retention_proxy,
    genre_stage_summary,
)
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


def _retention_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "genre": ["Niche", "Mid", "Wide", "Universal", "(no genres listed)"],
            "exposed_users": [100, 200, 300, 400, 5],
            "hold_rate_proxy": [0.35, 0.33, 0.31, 0.29, 0.50],
            "lift_vs_all_users_pp": [8.0, 6.0, 4.0, 2.0, 20.0],
        }
    )


def test_reach_lift_diagnostic_recovers_a_known_linear_relationship() -> None:
    result, fit = genre_reach_lift_diagnostic(_retention_frame(), total_users=400)

    assert "(no genres listed)" not in set(result["genre"])
    assert fit["genres"] == 4
    assert fit["correlation"] == pytest.approx(-1.0)
    assert fit["r_squared"] == pytest.approx(1.0)
    assert fit["slope_pp_per_reach_point"] == pytest.approx(-0.08)
    assert fit["intercept_pp"] == pytest.approx(10.0)
    assert result["residual_lift_pp"].abs().max() == pytest.approx(0.0, abs=1e-9)


def test_reach_lift_diagnostic_splits_lift_into_fitted_and_residual() -> None:
    frame = _retention_frame()
    frame.loc[frame["genre"] == "Niche", "lift_vs_all_users_pp"] = 10.0
    result, fit = genre_reach_lift_diagnostic(frame, total_users=400)

    rebuilt = result["predicted_lift_from_reach_pp"] + result["residual_lift_pp"]
    assert rebuilt.tolist() == pytest.approx(result["lift_vs_all_users_pp"].tolist())
    assert result["residual_lift_pp"].sum() == pytest.approx(0.0, abs=1e-9)
    niche = result[result["genre"] == "Niche"].iloc[0]
    assert niche["residual_lift_pp"] > 0
    assert fit["r_squared"] < 1.0


def test_reach_lift_diagnostic_rejects_an_invalid_user_count() -> None:
    with pytest.raises(ValueError):
        genre_reach_lift_diagnostic(_retention_frame(), total_users=0)


def test_early_mention_share_uses_both_periods(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    stage = genre_stage_summary(enriched, window_days=30)
    share = early_mention_share(stage)

    early = stage["early_mentions"].sum()
    later = stage["later_mentions"].sum()
    assert share == pytest.approx(early / (early + later))
    assert 0.0 <= share <= 1.0
