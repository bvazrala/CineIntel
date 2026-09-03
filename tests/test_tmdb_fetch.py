import json
from pathlib import Path

import pandas as pd
import pytest

from cineintel.data import load_movielens, prepare_ratings
from cineintel.tmdb_fetch import (
    CATALOG_COLUMNS,
    TMDBFetcher,
    build_catalog,
    fetch_catalog,
    load_catalog,
    rated_film_index,
)


class FakeFetcher:
    """Stands in for TMDB. Records every call so we can assert on caching."""

    def __init__(self, missing: set[int] | None = None) -> None:
        self.calls: list[int] = []
        self.missing = missing or set()

    def movie_details(self, tmdb_id: int) -> dict[str, object] | None:
        self.calls.append(tmdb_id)
        if tmdb_id in self.missing:
            return None
        return {
            "id": tmdb_id,
            "budget": tmdb_id * 1000,
            "revenue": tmdb_id * 4000,
            "popularity": 1.5,
            "vote_average": 6.5,
            "vote_count": 40,
            "runtime": 100,
            "release_date": "2001-01-01",
            "genres": [{"id": 1, "name": "Drama"}],
        }


def test_fetcher_requires_a_credential():
    with pytest.raises(ValueError):
        TMDBFetcher()


def test_rated_film_index_is_one_row_per_film(sample_data_dir: Path):
    enriched = prepare_ratings(load_movielens(sample_data_dir))
    index = rated_film_index(enriched)
    assert len(index) == enriched["movieId"].nunique()
    assert index["rating_count"].sum() == len(enriched)
    assert index["rating_count"].is_monotonic_decreasing


def test_fetch_writes_a_catalog_and_caches_every_film(sample_data_dir: Path, tmp_path: Path):
    fetcher = FakeFetcher()
    catalog, report = fetch_catalog(
        data_dir=sample_data_dir,
        cache_dir=tmp_path / "cache",
        output_path=tmp_path / "catalog.csv",
        fetcher=fetcher,
        workers=1,
        request_delay=0.0,
        progress_every=0,
    )
    assert list(catalog.columns) == CATALOG_COLUMNS
    assert report.requested == 3
    assert report.fetched == 3
    assert report.failed == 0
    assert (catalog["tmdb_status"] == "found").all()
    assert len(list((tmp_path / "cache").glob("*.json"))) == 3
    assert (tmp_path / "catalog.csv").exists()


def test_second_run_reads_the_cache_instead_of_the_network(sample_data_dir: Path, tmp_path: Path):
    first = FakeFetcher()
    fetch_catalog(
        data_dir=sample_data_dir,
        cache_dir=tmp_path / "cache",
        output_path=tmp_path / "catalog.csv",
        fetcher=first,
        workers=1,
        request_delay=0.0,
        progress_every=0,
    )
    second = FakeFetcher()
    _, report = fetch_catalog(
        data_dir=sample_data_dir,
        cache_dir=tmp_path / "cache",
        output_path=tmp_path / "catalog.csv",
        fetcher=second,
        workers=1,
        request_delay=0.0,
        progress_every=0,
    )
    assert second.calls == []
    assert report.cached_before == 3
    assert report.fetched == 0


def test_films_absent_from_tmdb_are_recorded_not_retried(sample_data_dir: Path, tmp_path: Path):
    fetcher = FakeFetcher(missing={202})
    catalog, report = fetch_catalog(
        data_dir=sample_data_dir,
        cache_dir=tmp_path / "cache",
        output_path=tmp_path / "catalog.csv",
        fetcher=fetcher,
        workers=1,
        request_delay=0.0,
        progress_every=0,
    )
    assert report.missing == 1
    row = catalog[catalog["tmdbId"] == 202].iloc[0]
    assert row["tmdb_status"] == "missing"
    assert pd.isna(row["budget"])
    assert (tmp_path / "cache" / "202.json").exists()


def test_a_corrupt_cache_file_does_not_break_the_catalog(sample_data_dir: Path, tmp_path: Path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "101.json").write_text("{not valid json", encoding="utf-8")
    (cache / "202.json").write_text(json.dumps({"budget": 5}), encoding="utf-8")

    enriched = prepare_ratings(load_movielens(sample_data_dir))
    index = rated_film_index(enriched).dropna(subset=["tmdbId"])
    catalog = build_catalog(index, cache)
    assert catalog.loc[catalog["tmdbId"] == 101, "tmdb_status"].iloc[0] == "missing"
    assert catalog.loc[catalog["tmdbId"] == 202, "budget"].iloc[0] == 5


def test_load_catalog_names_the_command_to_run(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="cineintel.tmdb_fetch"):
        load_catalog(tmp_path / "absent.csv")
