import json

from cineintel.eda import run_eda


def test_run_eda_writes_reproducible_outputs(sample_data_dir, tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    summary = run_eda(sample_data_dir, processed_dir, reports_dir, window_days=30)

    assert summary["ratings"] == 6
    assert (processed_dir / "ratings_enriched.csv").exists()
    assert (reports_dir / "tables" / "genre_retention_proxy.csv").exists()
    assert (reports_dir / "figures" / "genre_hold_rate_proxy.png").exists()
    saved_summary = json.loads((reports_dir / "eda_summary.json").read_text())
    assert saved_summary["users"] == 3


def test_run_eda_writes_reach_diagnostic_outputs(sample_data_dir, tmp_path) -> None:
    reports_dir = tmp_path / "reports"
    summary = run_eda(sample_data_dir, tmp_path / "processed", reports_dir, window_days=30)

    assert (reports_dir / "tables" / "genre_reach_lift_diagnostic.csv").exists()
    assert (reports_dir / "figures" / "genre_reach_vs_lift.png").exists()
    assert summary["reach_lift_genres"] == 2
    assert summary["mean_ratings_per_user"] == 2.0
    assert 0.0 <= summary["early_mention_share"] <= 1.0
    assert 0.0 <= summary["top_decile_share_of_ratings"] <= 1.0
