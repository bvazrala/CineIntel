import numpy as np
import pandas as pd
import pytest

from cineintel.lpm import (
    CONTROL_COLUMNS,
    build_user_features,
    fit_models,
    load_existing_features,
    run_lpm,
)


def _panel(users: int = 260, seed: int = 3) -> pd.DataFrame:
    """A MovieLens shaped panel where churn is mostly noise."""
    rng = np.random.default_rng(seed)
    genres = ["Drama", "Comedy", "Thriller", "Action", "Romance", "Horror", "Western"]
    rows = []
    for user in range(1, users + 1):
        start = pd.Timestamp("2005-01-01", tz="UTC") + pd.Timedelta(
            days=int(rng.integers(0, 2000))
        )
        returns = rng.random() < 0.45
        for _ in range(int(rng.integers(6, 40))):
            rows.append(
                {
                    "userId": user,
                    "movieId": int(rng.integers(1, 400)),
                    "rating": float(rng.choice([2.5, 3.0, 3.5, 4.0, 4.5])),
                    "rated_at": start + pd.Timedelta(days=int(rng.integers(0, 25))),
                    "genres": "|".join(
                        rng.choice(genres, size=int(rng.integers(1, 3)), replace=False)
                    ),
                }
            )
        if returns:
            for _ in range(int(rng.integers(3, 25))):
                rows.append(
                    {
                        "userId": user,
                        "movieId": int(rng.integers(1, 400)),
                        "rating": 4.0,
                        "rated_at": start + pd.Timedelta(days=int(rng.integers(40, 700))),
                        "genres": "Drama",
                    }
                )
    return pd.DataFrame(rows)


def _published_style_features(path, outcome: str = "active_after_window") -> pd.DataFrame:
    """A feature table written in the naming style the modelling module uses."""
    features, genres, _ = build_user_features(_panel(), window_days=30)
    frame = pd.DataFrame({"userId": features["userId"]})
    frame["early_ratings"] = features["early_ratings"]
    frame["early_active_days"] = features["early_active_days"]
    frame["ratings_per_active_day"] = features["early_ratings"] / features[
        "early_active_days"
    ].clip(lower=1)
    frame["early_mean_rating"] = features["mean_early_rating"]
    frame["early_rating_sd"] = features["sd_early_rating"]
    frame["early_distinct_genres"] = features["distinct_genres_early"]
    for column in genres:
        frame["exposed_" + column.replace("genre_", "")] = features[column].astype(int)
    frame[outcome] = features["active_after_window"]
    frame.to_csv(path, index=False)
    return frame


# --- feature construction -------------------------------------------------


def test_features_are_one_row_per_user_with_a_binary_outcome():
    features, genres, _ = build_user_features(_panel(), window_days=30)
    assert features["userId"].is_unique
    assert set(features["active_after_window"].unique()) <= {0, 1}
    assert 0 < features["active_after_window"].mean() < 1
    assert genres


def test_no_feature_is_measured_after_the_window():
    """Every control must come from inside the window, or the model leaks."""
    panel = _panel()
    features, _, _ = build_user_features(panel, window_days=30)
    first = panel.groupby("userId")["rated_at"].transform("min")
    inside = panel[panel["rated_at"] <= first + pd.Timedelta(days=30)]
    expected = inside.groupby("userId").size()
    actual = features.set_index("userId")["early_ratings"]
    assert actual.reindex(expected.index).equals(expected.astype(actual.dtype))
    assert (features["early_span_days"] <= 30 + 1e-9).all()


def test_widening_the_window_cannot_add_later_activity():
    narrow, _, _ = build_user_features(_panel(), window_days=7)
    wide, _, _ = build_user_features(_panel(), window_days=365)
    assert wide["active_after_window"].mean() <= narrow["active_after_window"].mean()


def test_high_reach_genres_are_dropped_and_named():
    panel = _panel()
    panel["genres"] = panel["genres"] + "|Drama"
    _, kept, dropped = build_user_features(panel, window_days=30, reach_threshold=0.985)
    assert "Drama" in dropped
    assert "genre_Drama" not in kept


def test_a_zero_day_window_is_rejected():
    with pytest.raises(ValueError, match="window_days"):
        build_user_features(_panel(), window_days=0)


# --- reusing a feature table another module wrote -------------------------


def test_an_existing_feature_table_is_read_and_split_correctly(tmp_path):
    path = tmp_path / "user_features.csv"
    _published_style_features(path)
    _, controls, genres, outcome, _ = load_existing_features(path)
    assert outcome == "active_after_window"
    assert all(name.startswith("exposed_") for name in genres)
    assert "userId" not in controls
    assert outcome not in controls
    assert "early_ratings" in controls


def test_the_outcome_column_can_be_named_explicitly(tmp_path):
    path = tmp_path / "user_features.csv"
    _published_style_features(path, outcome="kept_watching")
    with pytest.raises(ValueError, match="Could not find the outcome"):
        load_existing_features(path)
    _, _, _, outcome, _ = load_existing_features(path, outcome="kept_watching")
    assert outcome == "kept_watching"


def test_a_table_without_genre_columns_is_refused(tmp_path):
    path = tmp_path / "user_features.csv"
    pd.DataFrame(
        {"userId": [1, 2, 3], "early_ratings": [4, 5, 6], "active_after_window": [0, 1, 0]}
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="No genre columns"):
        load_existing_features(path)


def test_a_non_binary_outcome_is_refused(tmp_path):
    path = tmp_path / "user_features.csv"
    frame = _published_style_features(path)
    frame["active_after_window"] = 3
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="not binary"):
        load_existing_features(path)


def test_the_existing_table_is_never_overwritten(tmp_path):
    """Reusing a file must not clobber the module that produced it."""
    tables = tmp_path / "reports" / "tables"
    tables.mkdir(parents=True)
    path = tables / "user_features.csv"
    _published_style_features(path)
    before = path.read_bytes()
    run_lpm(reports_dir=tmp_path / "reports")
    assert path.read_bytes() == before
    assert not (tables / "lpm_user_features.csv").exists()


def test_rebuilding_writes_to_its_own_file(tmp_path, monkeypatch):
    monkeypatch.setattr("cineintel.lpm.load_movielens", lambda data_dir: None)
    monkeypatch.setattr("cineintel.lpm.prepare_ratings", lambda data: _panel(users=200))
    reports = tmp_path / "reports"
    summary = run_lpm(reports_dir=reports, rebuild=True)
    assert (reports / "tables" / "lpm_user_features.csv").exists()
    assert not (reports / "tables" / "user_features.csv").exists()
    assert summary["features_source"].startswith("rebuilt")


def test_published_logit_coefficients_are_merged_when_present(tmp_path):
    tables = tmp_path / "reports" / "tables"
    tables.mkdir(parents=True)
    frame = _published_style_features(tables / "user_features.csv")
    genres = [name for name in frame.columns if name.startswith("exposed_")]
    pd.DataFrame(
        {
            "predictor": genres,
            "coefficient": np.linspace(-1, 1, len(genres)),
            "kind": ["genre"] * len(genres),
        }
    ).to_csv(tables / "logit_coefficients.csv", index=False)

    run_lpm(reports_dir=tmp_path / "reports")
    result = pd.read_csv(tables / "lpm_vs_logit.csv")
    assert "published_logit_coef" in result.columns
    assert "direction_matches_published" in result.columns
    assert result["published_logit_coef"].notna().all()


def test_a_malformed_side_table_does_not_stop_the_run(tmp_path):
    tables = tmp_path / "reports" / "tables"
    tables.mkdir(parents=True)
    _published_style_features(tables / "user_features.csv")
    (tables / "logit_coefficients.csv").write_text("nothing,useful\n1,2\n", encoding="utf-8")
    summary = run_lpm(reports_dir=tmp_path / "reports")
    assert "published_logit_coef" not in pd.read_csv(tables / "lpm_vs_logit.csv").columns
    assert summary["users"] > 0


# --- the model comparison -------------------------------------------------


def test_the_two_models_agree_on_direction_and_size():
    features, genres, _ = build_user_features(_panel(), window_days=30)
    fitted = fit_models(features, genres)
    diagnostics = fitted["diagnostics"]
    assert len(fitted["comparison"]) == len(genres)
    assert diagnostics["sign_agreement"] >= 0.75
    assert diagnostics["coefficient_correlation"] >= 0.9
    assert diagnostics["max_abs_gap_pp"] < 15


def test_linear_coefficients_are_reported_in_percentage_points():
    features, genres, _ = build_user_features(_panel(), window_days=30)
    comparison = fit_models(features, genres)["comparison"]
    assert comparison["lpm_coef_pp"].abs().max() < 100
    assert (comparison["lpm_se_pp"] > 0).all()
    assert comparison["lpm_p"].between(0, 1).all()


def test_the_known_weakness_of_the_linear_model_is_measured():
    """Fitted probabilities can fall outside 0 to 1. Report it, do not hide it."""
    features, genres, _ = build_user_features(_panel(), window_days=30)
    diagnostics = fit_models(features, genres)["diagnostics"]
    assert 0.0 <= diagnostics["lpm_fitted_outside_unit_interval"] <= 1.0


def test_a_column_with_no_variance_is_dropped_and_named():
    features, genres, _ = build_user_features(_panel(), window_days=30)
    features["single_session"] = 0
    diagnostics = fit_models(features, genres, CONTROL_COLUMNS + ["single_session"])[
        "diagnostics"
    ]
    assert "single_session" in diagnostics["dropped_no_variance"]


def test_a_constant_outcome_is_refused_with_a_clear_message():
    features, genres, _ = build_user_features(_panel(), window_days=30)
    features["active_after_window"] = 1
    with pytest.raises(ValueError, match="same outcome"):
        fit_models(features, genres)


def test_an_empty_genre_block_is_refused():
    features, _, _ = build_user_features(_panel(), window_days=30)
    with pytest.raises(ValueError, match="reach filter"):
        fit_models(features, [])


def test_the_pipeline_writes_the_comparison_and_the_summary(tmp_path):
    tables = tmp_path / "reports" / "tables"
    tables.mkdir(parents=True)
    _published_style_features(tables / "user_features.csv")
    reports = tmp_path / "reports"
    summary = run_lpm(reports_dir=reports)

    assert (tables / "lpm_vs_logit.csv").exists()
    assert (reports / "figures" / "lpm_vs_logit.png").exists()
    assert (reports / "lpm_summary.json").exists()
    assert 0 <= summary["auc_controls_cv"] <= 1
    assert 0 <= summary["auc_full_cv"] <= 1
    assert summary["features_source"].endswith("user_features.csv")


def test_a_control_equal_to_the_sum_of_the_dummies_is_dropped():
    """A genre count control is the sum of the genre dummies. That is singular.

    OLS and the logistic fit resolve a singular matrix differently, so leaving
    it in makes the two sets of coefficients drift apart by a constant.
    """
    features, genres, _ = build_user_features(_panel(), window_days=30)
    features["genre_count"] = features[genres].sum(axis=1)
    fitted = fit_models(features, genres, CONTROL_COLUMNS + ["genre_count"])
    assert "genre_count" in fitted["diagnostics"]["dropped_collinear"]
    assert fitted["diagnostics"]["sign_agreement"] >= 0.85


def test_dropping_the_dependent_control_keeps_every_genre():
    """The redundant control goes. The genres under test stay."""
    features, genres, _ = build_user_features(_panel(), window_days=30)
    features["genre_count"] = features[genres].sum(axis=1)
    comparison = fit_models(features, genres, CONTROL_COLUMNS + ["genre_count"])[
        "comparison"
    ]
    assert set(comparison["term"]) == set(genres)


def test_near_constant_genres_are_dropped_when_reusing_a_table(tmp_path):
    """A dummy almost every user trips has no variance left to explain anything.

    Left in, it produces a huge unstable coefficient and the two models stop
    agreeing. The reach filter must apply whether features are rebuilt or read.
    """
    path = tmp_path / "user_features.csv"
    frame = _published_style_features(path)
    frame["exposed_Everywhere"] = 1
    frame.loc[frame.index[:2], "exposed_Everywhere"] = 0
    frame["exposed_Nowhere"] = 0
    frame.loc[frame.index[:2], "exposed_Nowhere"] = 1
    frame.to_csv(path, index=False)

    _, _, genres, _, dropped = load_existing_features(path, reach_threshold=0.985)
    assert "exposed_Everywhere" in dropped
    assert "exposed_Nowhere" in dropped
    assert "exposed_Everywhere" not in genres
    assert "exposed_Nowhere" not in genres


def test_the_reach_filter_keeps_the_models_agreeing(tmp_path):
    """With the near constant column left in, the comparison falls apart."""
    path = tmp_path / "user_features.csv"
    frame = _published_style_features(path)
    frame["exposed_Everywhere"] = 1
    frame.loc[frame.index[:1], "exposed_Everywhere"] = 0
    frame.to_csv(path, index=False)

    _, controls, genres, outcome, _ = load_existing_features(path, reach_threshold=0.985)
    filtered = fit_models(frame, genres, controls, outcome)["diagnostics"]

    unfiltered = fit_models(frame, genres + ["exposed_Everywhere"], controls, outcome)[
        "diagnostics"
    ]
    assert filtered["coefficient_correlation"] > unfiltered["coefficient_correlation"]
    assert filtered["max_abs_gap_pp"] < unfiltered["max_abs_gap_pp"]


def test_a_repeated_column_name_does_not_crash_the_design_matrix():
    features, genres, _ = build_user_features(_panel(), window_days=30)
    comparison = fit_models(features, genres + [genres[0]])["comparison"]
    assert len(comparison) == len(genres)
