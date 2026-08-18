from pathlib import Path

import pandas as pd
import pytest

from cineintel.data import MovieLensData


@pytest.fixture
def sample_data() -> MovieLensData:
    ratings = pd.DataFrame(
        [
            [1, 1, 4.0, _timestamp("2020-01-01")],
            [1, 3, 5.0, _timestamp("2020-02-15")],
            [2, 2, 3.0, _timestamp("2020-01-01")],
            [2, 1, 3.5, _timestamp("2020-01-02")],
            [3, 1, 4.5, _timestamp("2020-01-01")],
            [3, 2, 4.0, _timestamp("2020-02-10")],
        ],
        columns=["userId", "movieId", "rating", "timestamp"],
    )
    movies = pd.DataFrame(
        [
            [1, "Drama One (2019)", "Drama"],
            [2, "Comedy One (2018)", "Comedy"],
            [3, "Action One (2020)", "Action|Thriller"],
        ],
        columns=["movieId", "title", "genres"],
    )
    links = pd.DataFrame(
        [[1, 11, 101], [2, 22, 202], [3, 33, 303]],
        columns=["movieId", "imdbId", "tmdbId"],
    )
    return MovieLensData(ratings=ratings, movies=movies, links=links)


@pytest.fixture
def sample_data_dir(tmp_path: Path, sample_data: MovieLensData) -> Path:
    data_dir = tmp_path / "ml-latest-small"
    data_dir.mkdir()
    sample_data.ratings.to_csv(data_dir / "ratings.csv", index=False)
    sample_data.movies.to_csv(data_dir / "movies.csv", index=False)
    sample_data.links.to_csv(data_dir / "links.csv", index=False)
    return data_dir


def _timestamp(value: str) -> int:
    return int(pd.Timestamp(value, tz="UTC").timestamp())
