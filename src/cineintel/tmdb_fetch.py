"""Bulk TMDB enrichment for every rated film in the MovieLens catalog.

The fetch is resume safe. Each film is written to its own JSON file under the
cache directory, so an interrupted run costs nothing. Re-running skips films
that are already cached.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import pandas as pd
import requests
from dotenv import load_dotenv

from cineintel.data import load_movielens, prepare_ratings
from cineintel.paths import MOVIELENS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_CACHE_DIR = RAW_DATA_DIR / "tmdb_cache"
TMDB_CATALOG_PATH = PROCESSED_DATA_DIR / "tmdb_catalog.csv"

CATALOG_COLUMNS = [
    "movieId",
    "tmdbId",
    "title",
    "rating_count",
    "mean_rating",
    "budget",
    "revenue",
    "popularity",
    "vote_average",
    "vote_count",
    "runtime",
    "release_date",
    "tmdb_genres",
    "tmdb_status",
]


@dataclass
class FetchReport:
    requested: int
    cached_before: int
    fetched: int
    missing: int
    failed: int

    def as_dict(self) -> dict[str, int]:
        return {
            "requested": self.requested,
            "cached_before": self.cached_before,
            "fetched": self.fetched,
            "missing": self.missing,
            "failed": self.failed,
        }


class TMDBFetcher:
    """Minimal TMDB reader that accepts either credential style.

    TMDB issues two kinds of credential. The v4 read access token goes in an
    Authorization header. The older v3 API key goes in a query parameter. This
    class accepts whichever one is present so the run does not fail at the
    first request.
    """

    def __init__(
        self,
        access_token: str = "",
        api_key: str = "",
        session: requests.Session | None = None,
        timeout: int = 20,
        max_retries: int = 4,
    ) -> None:
        if not access_token and not api_key:
            raise ValueError(
                "Set TMDB_ACCESS_TOKEN (v4 read token) or TMDB_API_KEY (v3 key) "
                "in your environment or in a .env file"
            )
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        if access_token:
            self.session.headers.update({"Authorization": f"Bearer {access_token}"})

    @classmethod
    def from_environment(cls, **kwargs: object) -> "TMDBFetcher":
        load_dotenv()
        return cls(
            access_token=os.getenv("TMDB_ACCESS_TOKEN", ""),
            api_key=os.getenv("TMDB_API_KEY", ""),
            **kwargs,  # type: ignore[arg-type]
        )

    def movie_details(self, tmdb_id: int) -> dict[str, object] | None:
        """Return the TMDB payload, or None when the film is not in TMDB."""
        params = {"api_key": self.api_key} if self.api_key else None
        url = f"{TMDB_BASE_URL}/movie/{tmdb_id}"

        for attempt in range(self.max_retries):
            response = self.session.get(url, params=params, timeout=self.timeout)
            if response.status_code == 404:
                return None
            if response.status_code == 429:
                wait = float(response.headers.get("Retry-After", 1.0))
                time.sleep(wait + 0.25)
                continue
            if response.status_code >= 500:
                time.sleep(0.5 * (attempt + 1))
                continue
            response.raise_for_status()
            return response.json()

        raise RuntimeError(f"TMDB did not answer for movie {tmdb_id} after retries")


def rated_film_index(enriched: pd.DataFrame) -> pd.DataFrame:
    """One row per rated film with its TMDB id and observed attention."""
    index = (
        enriched.groupby(["movieId", "title", "genres"], as_index=False)
        .agg(rating_count=("rating", "size"), mean_rating=("rating", "mean"))
        .merge(
            enriched[["movieId", "tmdbId"]].drop_duplicates("movieId"),
            on="movieId",
            how="left",
            validate="one_to_one",
        )
    )
    return index.sort_values("rating_count", ascending=False).reset_index(drop=True)


def _cache_path(cache_dir: Path, tmdb_id: int) -> Path:
    return Path(cache_dir) / f"{tmdb_id}.json"


def _read_cached(cache_dir: Path, tmdb_id: int) -> dict[str, object] | None:
    path = _cache_path(cache_dir, tmdb_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        path.unlink()
        return None


def fetch_catalog(
    data_dir: Path = MOVIELENS_DIR,
    cache_dir: Path = TMDB_CACHE_DIR,
    output_path: Path = TMDB_CATALOG_PATH,
    fetcher: TMDBFetcher | None = None,
    limit: int | None = None,
    workers: int = 8,
    request_delay: float = 0.02,
    progress_every: int = 250,
) -> tuple[pd.DataFrame, FetchReport]:
    """Fetch TMDB details for every rated film and write one flat catalog."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    enriched = prepare_ratings(load_movielens(data_dir))
    index = rated_film_index(enriched)
    index = index.dropna(subset=["tmdbId"])
    if limit is not None:
        index = index.head(limit)

    targets = [int(value) for value in index["tmdbId"].tolist()]
    cached_before = sum(1 for tmdb_id in targets if _cache_path(cache_dir, tmdb_id).exists())
    outstanding = [
        tmdb_id for tmdb_id in targets if not _cache_path(cache_dir, tmdb_id).exists()
    ]

    counters = {"fetched": 0, "missing": 0, "failed": 0}
    lock = Lock()

    if outstanding:
        fetcher = fetcher or TMDBFetcher.from_environment()

        def worker(tmdb_id: int) -> None:
            try:
                payload = fetcher.movie_details(tmdb_id)
            except Exception:  # noqa: BLE001 - one bad film must not stop the run
                with lock:
                    counters["failed"] += 1
                return
            record = payload if payload is not None else {"tmdb_missing": True}
            _cache_path(cache_dir, tmdb_id).write_text(
                json.dumps(record), encoding="utf-8"
            )
            with lock:
                if payload is None:
                    counters["missing"] += 1
                else:
                    counters["fetched"] += 1
                done = counters["fetched"] + counters["missing"]
                if progress_every and done % progress_every == 0:
                    print(f"  fetched {done:,} of {len(outstanding):,}", flush=True)
            if request_delay:
                time.sleep(request_delay)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(worker, outstanding))

    catalog = build_catalog(index, cache_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output_path, index=False)

    report = FetchReport(
        requested=len(targets),
        cached_before=cached_before,
        fetched=counters["fetched"],
        missing=counters["missing"],
        failed=counters["failed"],
    )
    return catalog, report


def build_catalog(index: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """Flatten cached TMDB payloads into one row per film."""
    rows: list[dict[str, object]] = []
    for film in index.itertuples(index=False):
        tmdb_id = int(film.tmdbId)
        payload = _read_cached(Path(cache_dir), tmdb_id) or {}
        is_missing = bool(payload.get("tmdb_missing")) or not payload
        genres = payload.get("genres") or []
        rows.append(
            {
                "movieId": int(film.movieId),
                "tmdbId": tmdb_id,
                "title": film.title,
                "rating_count": int(film.rating_count),
                "mean_rating": round(float(film.mean_rating), 3),
                "budget": None if is_missing else payload.get("budget"),
                "revenue": None if is_missing else payload.get("revenue"),
                "popularity": None if is_missing else payload.get("popularity"),
                "vote_average": None if is_missing else payload.get("vote_average"),
                "vote_count": None if is_missing else payload.get("vote_count"),
                "runtime": None if is_missing else payload.get("runtime"),
                "release_date": None if is_missing else payload.get("release_date"),
                "tmdb_genres": (
                    ""
                    if is_missing
                    else "|".join(str(genre.get("name", "")) for genre in genres)
                ),
                "tmdb_status": "missing" if is_missing else "found",
            }
        )
    return pd.DataFrame(rows, columns=CATALOG_COLUMNS)


def load_catalog(path: Path = TMDB_CATALOG_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No TMDB catalog at {path}. Run: python -m cineintel.tmdb_fetch"
        )
    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="cineintel.tmdb_fetch")
    parser.add_argument("--limit", type=int, default=None, help="Fetch only the N most rated films")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--delay", type=float, default=0.02)
    args = parser.parse_args(argv)

    catalog, report = fetch_catalog(
        limit=args.limit, workers=args.workers, request_delay=args.delay
    )
    found = int((catalog["tmdb_status"] == "found").sum())
    print(f"TMDB catalog written to {TMDB_CATALOG_PATH}")
    print(f"  films requested   {report.requested:,}")
    print(f"  already cached    {report.cached_before:,}")
    print(f"  fetched this run  {report.fetched:,}")
    print(f"  not in TMDB       {report.missing:,}")
    print(f"  failed            {report.failed:,}")
    print(f"  usable records    {found:,} ({found / max(len(catalog), 1):.1%})")
    if report.failed:
        print("Some films failed. Re-run the same command to retry only those.")


if __name__ == "__main__":
    main()
