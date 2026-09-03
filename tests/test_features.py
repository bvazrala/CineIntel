import pytest

from cineintel.data import prepare_ratings
from cineintel.features import CONTROL_COLUMNS, exposure_columns, user_features


def test_user_features_returns_one_row_per_user(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    features = user_features(enriched, window_days=30)

    assert len(features) == enriched["userId"].nunique()
    assert features["userId"].is_unique
    for column in CONTROL_COLUMNS:
        assert column in features.columns


def test_outcome_marks_only_users_active_after_the_window(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    features = user_features(enriched, window_days=30).set_index("userId")

    # Users 1 and 3 rate again well after day thirty, user 2 does not.
    assert features.loc[1, "active_after_window"] == 1
    assert features.loc[3, "active_after_window"] == 1
    assert features.loc[2, "active_after_window"] == 0


def test_features_ignore_activity_after_the_window(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    frame = user_features(enriched, window_days=30)
    features = frame.set_index("userId")

    # User 1 rates one Drama inside the window and one Action title on day 45.
    assert features.loc[1, "early_ratings"] == 1
    assert features.loc[1, "exposed_Drama"] == 1
    assert features.loc[1, "single_session"] == 1
    # The later Action rating must not create an exposure column at all.
    assert "exposed_Action" not in frame.columns


def test_exposure_columns_are_binary_and_exclude_unlabelled(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    features = user_features(enriched, window_days=30)
    columns = exposure_columns(features)

    assert columns
    assert all(features[column].isin([0, 1]).all() for column in columns)
    assert not any("no_genres" in column for column in columns)


def test_recency_measures_silence_before_the_window_closes(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    features = user_features(enriched, window_days=30).set_index("userId")

    # User 2 rates on day zero and day one, so one day of the window is used.
    assert features.loc[2, "early_active_days"] == 2
    assert features.loc[2, "early_recency_days"] == 29


def test_user_features_rejects_an_invalid_window(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    with pytest.raises(ValueError):
        user_features(enriched, window_days=0)
