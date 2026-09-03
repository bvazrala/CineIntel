import numpy as np
import pandas as pd
import pytest

from cineintel.features import user_features
from cineintel.modeling import fit_activity_models, save_model_outputs

GENRES = ["Drama", "Comedy", "Action", "Horror", "Documentary"]


@pytest.fixture
def planted_panel() -> pd.DataFrame:
    """Synthetic ratings where Documentary exposure raises later activity beyond volume.

    Drama is given to every user so its exposure rate is one, which lets the tests
    check that a near universal genre is removed before fitting.
    """
    rng = np.random.default_rng(0)
    rows: list[dict[str, object]] = []

    def add(user_id: int, index: int, genre: str, start: pd.Timestamp, offset: int) -> None:
        rows.append(
            {
                "userId": user_id,
                "movieId": index,
                "rating": float(rng.integers(2, 6)),
                "rated_at": start + pd.to_timedelta(offset, "D"),
                "genres": genre,
            }
        )

    for user_id in range(1, 401):
        heavy = rng.random() < 0.4
        start = pd.Timestamp("2016-01-01") + pd.to_timedelta(int(rng.integers(0, 600)), "D")
        documentary = rng.random() < (0.55 if heavy else 0.20)

        add(user_id, 1000, "Drama", start, 0)
        if documentary:
            add(user_id, 1001, "Documentary", start, int(rng.integers(0, 28)))
        for index, genre in enumerate(["Comedy", "Action", "Horror"], start=1002):
            if rng.random() < 0.55:
                add(user_id, index, genre, start, int(rng.integers(0, 28)))

        filler = int(rng.integers(12, 55) if heavy else rng.integers(2, 10))
        for index in range(filler):
            genre = ["Comedy", "Action", "Horror"][int(rng.integers(0, 3))]
            add(user_id, 1100 + index, genre, start, int(rng.integers(0, 28)))

        if rng.random() < 0.12 + 0.30 * heavy + 0.25 * documentary:
            for index in range(int(rng.integers(1, 10))):
                add(user_id, 2000 + index, "Drama", start, int(rng.integers(40, 300)))

    return pd.DataFrame(rows)


def test_model_recovers_a_planted_genre_association(planted_panel) -> None:
    result = fit_activity_models(user_features(planted_panel, window_days=30))
    coefficients = result["coefficients"]
    documentary = coefficients[coefficients["predictor"] == "exposed_Documentary"].iloc[0]

    assert documentary["odds_ratio"] > 1
    assert documentary["odds_ratio_lower"] > 1
    assert documentary["p_value"] < 0.05


def test_genre_exposure_adds_information_beyond_controls(planted_panel) -> None:
    result = fit_activity_models(user_features(planted_panel, window_days=30))

    assert result["comparison"].shape[0] == 2
    assert result["likelihood_ratio"]["p_value"] < 0.05
    assert result["likelihood_ratio"]["degrees_of_freedom"] == len(result["genres"])


def test_holdout_auc_is_reported_for_both_models(planted_panel) -> None:
    """In sample fit always improves when predictors are added, so the holdout
    number is reported separately and is allowed to move in either direction."""
    result = fit_activity_models(user_features(planted_panel, window_days=30))
    scores = result["comparison"]["holdout_auc"]

    assert scores.between(0.0, 1.0).all()
    assert scores.notna().all()
    assert isinstance(result["auc_gain"], float)


def test_near_constant_exposures_are_dropped(planted_panel) -> None:
    result = fit_activity_models(user_features(planted_panel, window_days=30))
    dropped = {entry["predictor"] for entry in result["dropped_genres"]}

    # Drama reaches almost every user, so it cannot separate the two outcome groups.
    assert "exposed_Drama" in dropped
    assert "exposed_Drama" not in result["genres"]


def test_collinear_controls_are_removed_before_fitting(planted_panel) -> None:
    result = fit_activity_models(user_features(planted_panel, window_days=30))
    reasons = {
        entry["predictor"]: entry.get("reason", "") for entry in result["dropped_genres"]
    }

    assert any("linearly dependent" in reason for reason in reasons.values())
    assert len(result["controls"]) == len(set(result["controls"]))


def test_save_model_outputs_writes_tables_and_figure(planted_panel, tmp_path) -> None:
    result = fit_activity_models(user_features(planted_panel, window_days=30))
    tables = tmp_path / "tables"
    figures = tmp_path / "figures"
    save_model_outputs(result, tables, figures)

    assert (tables / "logit_model_comparison.csv").exists()
    assert (tables / "logit_coefficients.csv").exists()
    assert (figures / "logit_odds_ratios.png").exists()


def test_model_requires_both_outcome_classes(planted_panel) -> None:
    features = user_features(planted_panel, window_days=30)
    features["active_after_window"] = 0
    with pytest.raises(ValueError):
        fit_activity_models(features)
