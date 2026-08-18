import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from cineintel.data import load_movielens, prepare_ratings
from cineintel.paths import MOVIELENS_DIR, PROCESSED_DATA_DIR

TMDB_BASE_URL = "https://api.themoviedb.org/3"


class TMDBClient:
    def __init__(
        self,
        access_token: str,
        session: requests.Session | None = None,
        timeout: int = 20,
    ) -> None:
        if not access_token:
            raise ValueError("A TMDB API Read Access Token is required")
        self.session = session or requests.Session()
        self.timeout = timeout
        self.session.headers.update(
            {
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
            }
        )

    @classmethod
    def from_environment(cls) -> "TMDBClient":
        load_dotenv()
        return cls(os.getenv("TMDB_ACCESS_TOKEN", ""))

    def movie_details(self, tmdb_id: int) -> dict[str, object]:
        response = self.session.get(f"{TMDB_BASE_URL}/movie/{tmdb_id}", timeout=self.timeout)
        response.raise_for_status()
        return response.json()


def select_top_movies(enriched: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    if limit < 1:
        raise ValueError("limit must be at least 1")
    return (
        enriched.dropna(subset=["tmdbId"])
        .groupby(["movieId", "title", "tmdbId"], as_index=False)
        .agg(rating_count=("rating", "size"), mean_rating=("rating", "mean"))
        .sort_values(["rating_count", "mean_rating"], ascending=[False, False])
        .head(limit)
        .reset_index(drop=True)
    )


def enrich_top_movies(
    data_dir: Path = MOVIELENS_DIR,
    output_path: Path = PROCESSED_DATA_DIR / "tmdb_movies.csv",
    limit: int = 10,
    client: TMDBClient | None = None,
    request_delay: float = 0.05,
) -> pd.DataFrame:
    enriched = prepare_ratings(load_movielens(data_dir))
    selected = select_top_movies(enriched, limit)
    client = client or TMDBClient.from_environment()
    rows: list[dict[str, object]] = []

    for movie in selected.itertuples(index=False):
        payload = client.movie_details(int(movie.tmdbId))
        rows.append(
            {
                "movieId": int(movie.movieId),
                "title": movie.title,
                "tmdbId": int(movie.tmdbId),
                "rating_count": int(movie.rating_count),
                "mean_rating": round(float(movie.mean_rating), 3),
                "budget": payload.get("budget") or None,
                "revenue": payload.get("revenue") or None,
                "popularity": payload.get("popularity"),
                "release_date": payload.get("release_date"),
                "runtime": payload.get("runtime"),
                "tmdb_genres": "|".join(genre["name"] for genre in payload.get("genres", [])),
            }
        )
        if request_delay:
            time.sleep(request_delay)

    result = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result
