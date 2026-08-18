from cineintel.data import prepare_ratings
import pandas as pd

from cineintel.tmdb import TMDBClient, enrich_top_movies, select_top_movies


class FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return {"budget": 0, "revenue": 100, "genres": [{"name": "Drama"}]}


class FakeSession:
    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self.requested_url = ""

    def get(self, url: str, timeout: int) -> FakeResponse:
        self.requested_url = url
        assert timeout == 20
        return FakeResponse()


class FakeClient:
    def movie_details(self, tmdb_id: int) -> dict[str, object]:
        return {
            "budget": 0,
            "revenue": 1_000_000,
            "popularity": 10.5,
            "release_date": "2019-01-01",
            "runtime": 100,
            "genres": [{"name": "Drama"}],
        }


def test_tmdb_client_uses_bearer_token() -> None:
    session = FakeSession()
    client = TMDBClient("secret", session=session)
    payload = client.movie_details(101)

    assert session.headers["Authorization"] == "Bearer secret"
    assert session.requested_url.endswith("/movie/101")
    assert payload["revenue"] == 100


def test_select_top_movies_ranks_by_rating_count(sample_data) -> None:
    enriched = prepare_ratings(sample_data)
    selected = select_top_movies(enriched, limit=2)

    assert list(selected["movieId"]) == [1, 2]


def test_enrichment_runs_without_network(sample_data_dir, tmp_path) -> None:
    output_path = tmp_path / "tmdb_movies.csv"
    result = enrich_top_movies(
        data_dir=sample_data_dir,
        output_path=output_path,
        limit=1,
        client=FakeClient(),
        request_delay=0,
    )

    assert output_path.exists()
    assert pd.isna(result.loc[0, "budget"])
    assert result.loc[0, "revenue"] == 1_000_000
