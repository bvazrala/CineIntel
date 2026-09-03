# CineIntel

CineIntel is an analytics pipeline for the question: which movie genres attract users early, and which are associated with continued activity later?

The current milestone uses MovieLens Latest Small to produce a reproducible exploratory data analysis. TMDB enrichment is optional and deliberately limited to the most-rated movies.

## Current scope

- Download and validate MovieLens Latest Small
- Join ratings, movie genres, and TMDB identifiers
- Produce summary tables and presentation-ready charts
- Compare genre activity inside and after a 30-day observation window
- Estimate a descriptive genre-level continued-activity proxy
- Run a descriptive genre-level reach and lift diagnostic
- Optionally fetch TMDB budget, revenue, popularity, release date, and runtime
- Test all analytics with small local fixtures and no network calls

Clustering, BG/NBD, SHAP, content economics, and the Streamlit dashboard remain later milestones.

## Setup

Run these commands in Terminal:

```bash
git clone https://github.com/bvazrala/CineIntel.git
cd CineIntel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Generate the complete EDA:

```bash
cineintel eda
```

This downloads MovieLens Small when needed, writes a joined dataset to `data/processed/`, and creates tables and charts in `reports/`.

Run the tests:

```bash
pytest
```

## TMDB enrichment

Create a TMDB API Read Access Token, copy the environment template, and place the token in `.env`:

```bash
cp .env.example .env
```

Then enrich the 10 most-rated movies:

```bash
cineintel tmdb --limit 10
```

The result is saved to `data/processed/tmdb_movies.csv`. API credentials and downloaded data are excluded from Git.

## EDA definitions

The first rating timestamp for each user starts a 30-day observation window. A user is marked as active later if they record at least one rating after that window. Genre exposure is binary per user inside the observation window.

The reach and lift diagnostic regresses each genre's lift above the baseline on the share of users exposed during the window. It covers the 19 labelled genres and excludes `(no genres listed)`. It reports a correlation, an R squared, and a residual lift per genre. It is a descriptive genre-level diagnostic across 19 observations, not a user-level model and not a causal estimate. Reach is mechanically bounded, because a genre exposed to almost every user sits close to the overall baseline by construction.

The resulting hold rate is a descriptive proxy, not a cancellation rate or causal estimate. MovieLens records ratings rather than viewing or subscription activity, users may rate movies in batches, and the sample contains movie enthusiasts rather than a representative streaming subscriber base.

## Project structure

```text
src/cineintel/       pipeline code
tests/               offline tests
data/raw/            downloaded MovieLens files
data/processed/      joined data and TMDB output
reports/tables/      EDA tables, including genre_reach_lift_diagnostic.csv
reports/figures/     EDA charts, including genre_reach_vs_lift.png
```

## Data sources

- [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/), GroupLens Research
- [TMDB API](https://developer.themoviedb.org/reference/movie-details)

MovieLens Latest Small is a development dataset used here to demonstrate progress. It is not the final research sample.

This product uses the TMDB API but is not endorsed or certified by TMDB.
