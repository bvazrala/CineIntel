# CineIntel

CineIntel is a reproducible analytics pipeline that decides how a streaming service should divide a fixed content budget across genres. It joins MovieLens viewing behavior to production budget data from The Movie Database, tests whether genre predicts whether a user stays active, and turns the answer into a budget allocation with a stated benchmark and a stated margin.

## The question

Content is the largest discretionary line a streaming service controls, and it gets committed at the level of genre, months or years before anyone observes the return. The usual approach is to divide the budget evenly across genres or to divide it in proportion to what the content costs. Neither is tested against an alternative, so neither carries a known margin or failure condition. CineIntel tests both.

## What it found

Genre does not predict continued activity. Adding twelve genre indicators to a model that already controls for early activity volume moves holdout AUC from 0.842 down to 0.790, and the genre block returns p = 0.750. Reach alone explains 89.4 percent of the cross genre variation in apparent loyalty, so the niche genre advantage that shows up in a raw comparison is mostly a measurement artifact.

That null removes a dimension from the decision. With no genre carrying a loyalty premium, allocation reduces to attention per dollar, which varies across the catalog by a factor of 9.55. On a fixed $100 million budget, an evidence weighted split buys 42.1 percent more attention than an even split, or releases $29,615,414 while holding attention constant. A cost proportional split, which resembles how budgets usually evolve, loses to both.

## How it works

Three models run in sequence, and each one shapes the next.

1. **Reach diagnostic.** Ordinary least squares across 19 genres, fitting lift against reach. A genre reaching almost everyone cannot depart far from a baseline computed on those same users, so part of the relationship is mechanical. Fitting it explicitly leaves the residual, which is what a genre would have to earn on its own.
2. **Continued activity model.** Logistic regression at the user level over 610 users. A thirty day observation window supplies every predictor and the outcome comes from after that window, so nothing leaks. A linear probability model runs on the identical design matrix as a specification check, and the two agree at a coefficient correlation of 0.994.
3. **Economic allocation.** Attention and production budget are attributed fractionally by genre count per film, which keeps genre totals summing back to catalog totals. The yield index sets the catalog average at 100, and weights follow yield under a 25 percent concentration cap.

## Install

```bash
git clone https://github.com/bvazrala/CineIntel
cd CineIntel
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

```bash
python -m cineintel.tmdb_fetch   # join the catalog to TMDB, requires an API key
cineintel eda                    # descriptive figures and tables
cineintel model                  # reach diagnostic and continued activity model
cineintel sweep                  # licensing rate sensitivity, 5 to 50 percent
```

Every figure and table lands in `reports/figures` and `reports/tables`, and each run reproduces.

## Data

MovieLens Latest Small: 100,836 ratings from 610 users across 9,742 films, recorded between March 1996 and September 2018. Of 9,716 films eligible for matching, 9,603 join to TMDB on `tmdbId`, a rate of 98.8 percent.

TMDB records a production budget of zero where the figure was never reported, so the pipeline recodes those as missing rather than treating the films as free. Budget coverage reaches 66.0 percent of films, and those priced films carry 92.3 percent of all rating activity.

## What it does not do

The panel is 610 self selected MovieLens members, not a streaming audience. Ratings proxy attention and are not completed views. Production budget stands in for licensing cost. Film Noir budgets sit in nominal 1940s dollars with no inflation adjustment, which overstates its yield. No exposure was assigned to anyone, so every relationship here is association rather than cause. Read the magnitudes as directional.

## Tests

```bash
pytest
```

Roughly 70 tests cover loading, joining, window separation, the analytical functions, artifact generation, and the TMDB adapter. They confirm the code does what it says. They do not validate any finding.
