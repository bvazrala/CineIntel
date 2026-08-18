from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from cineintel.paths import MOVIELENS_DIR

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REQUIRED_COLUMNS = {
    "ratings.csv": {"userId", "movieId", "rating", "timestamp"},
    "movies.csv": {"movieId", "title", "genres"},
    "links.csv": {"movieId", "imdbId", "tmdbId"},
}


@dataclass(frozen=True)
class MovieLensData:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    links: pd.DataFrame


def download_movielens(
    data_dir: Path = MOVIELENS_DIR,
    url: str = MOVIELENS_URL,
    force: bool = False,
) -> Path:
    data_dir = Path(data_dir)
    expected_files = [data_dir / name for name in REQUIRED_COLUMNS]
    if not force and all(path.exists() for path in expected_files):
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        archive = BytesIO(response.read())

    with ZipFile(archive) as zip_file:
        for filename in REQUIRED_COLUMNS:
            member = f"ml-latest-small/{filename}"
            (data_dir / filename).write_bytes(zip_file.read(member))

    return data_dir


def load_movielens(data_dir: Path = MOVIELENS_DIR) -> MovieLensData:
    data_dir = Path(data_dir)
    missing = [name for name in REQUIRED_COLUMNS if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing MovieLens files: {', '.join(missing)}")

    frames = {name: pd.read_csv(data_dir / name) for name in REQUIRED_COLUMNS}
    for filename, required in REQUIRED_COLUMNS.items():
        absent = required - set(frames[filename].columns)
        if absent:
            raise ValueError(f"{filename} is missing columns: {sorted(absent)}")

    return MovieLensData(
        ratings=frames["ratings.csv"],
        movies=frames["movies.csv"],
        links=frames["links.csv"],
    )


def prepare_ratings(data: MovieLensData) -> pd.DataFrame:
    ratings = data.ratings.copy()
    movies = data.movies.copy()
    links = data.links.copy()

    if ratings.duplicated(["userId", "movieId", "timestamp"]).any():
        raise ValueError("ratings.csv contains duplicate rating events")
    if not ratings["rating"].between(0.5, 5.0).all():
        raise ValueError("ratings must be between 0.5 and 5.0")

    ratings["rated_at"] = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    movies["release_year"] = pd.to_numeric(
        movies["title"].str.extract(r"\((\d{4})\)$", expand=False),
        errors="coerce",
    ).astype("Int64")
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce").astype("Int64")

    enriched = ratings.merge(movies, on="movieId", how="left", validate="many_to_one")
    enriched = enriched.merge(links, on="movieId", how="left", validate="many_to_one")
    if len(enriched) != len(ratings) or enriched["title"].isna().any():
        raise ValueError("MovieLens joins did not preserve every rating")

    return enriched.sort_values(["userId", "rated_at", "movieId"]).reset_index(drop=True)


def save_processed_ratings(enriched: pd.DataFrame, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False)
    return output_path
