import pandas as pd

from cineintel.data import MovieLensData, load_movielens, prepare_ratings


def test_load_and_prepare_preserves_ratings(sample_data_dir) -> None:
    data = load_movielens(sample_data_dir)
    enriched = prepare_ratings(data)

    assert len(enriched) == 6
    assert str(enriched["rated_at"].dtype) == "datetime64[ns, UTC]"
    assert enriched.loc[enriched["movieId"] == 1, "release_year"].iloc[0] == 2019
    assert enriched["tmdbId"].dtype == pd.Int64Dtype()


def test_prepare_rejects_duplicate_events(sample_data: MovieLensData) -> None:
    duplicated = pd.concat([sample_data.ratings, sample_data.ratings.iloc[[0]]], ignore_index=True)
    invalid = MovieLensData(duplicated, sample_data.movies, sample_data.links)

    try:
        prepare_ratings(invalid)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("Expected duplicate ratings to be rejected")
