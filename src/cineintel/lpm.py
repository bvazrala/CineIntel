"""Linear probability model beside the logistic model.

The logistic model is the right tool for inference on a binary outcome. Its
coefficients are log odds, which no marketing audience reads. The linear
probability model fits the same binary outcome with OLS, so every coefficient
is already in percentage points.

The two models are fitted on an identical feature matrix. If they agree on
sign and rough size, the readable one can carry the story and the rigorous one
can back it up.

Standard errors are heteroskedasticity consistent (HC1). A linear model on a
binary outcome always has heteroskedastic errors, so plain OLS errors would be
wrong.
"""

import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from cineintel.data import load_movielens, prepare_ratings
from cineintel.paths import MOVIELENS_DIR, REPORTS_DIR

NO_GENRE_LABEL = "(no genres listed)"
GENRE_PREFIXES = ("exposed_", "genre_")
OUTCOME_CANDIDATES = (
    "active_after_window",
    "active_later",
    "continued_activity",
    "retained",
    "is_retained",
    "held",
    "outcome",
    "y",
)
CONTROL_COLUMNS = [
    "log_early_ratings",
    "early_active_days",
    "early_span_days",
    "mean_early_rating",
    "sd_early_rating",
    "distinct_genres_early",
    "first_rating_year",
]


def build_user_features(
    enriched: pd.DataFrame,
    window_days: int = 30,
    reach_threshold: float = 0.985,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build one row per user from the observation window only.

    The outcome comes from ratings after the window. Nothing measured after the
    window enters the features, so there is no leakage.

    Genres seen by more than reach_threshold of users carry almost no variance.
    They cannot separate anyone, so they are dropped and reported.
    """
    if window_days < 1:
        raise ValueError("window_days must be at least 1")

    frame = enriched.copy()
    first_rating = frame.groupby("userId")["rated_at"].transform("min")
    frame["inside_window"] = frame["rated_at"] <= first_rating + pd.to_timedelta(
        window_days, unit="D"
    )

    early = frame[frame["inside_window"]]
    later_users = set(frame.loc[~frame["inside_window"], "userId"])

    features = early.groupby("userId").agg(
        early_ratings=("movieId", "size"),
        mean_early_rating=("rating", "mean"),
        sd_early_rating=("rating", "std"),
        first_seen=("rated_at", "min"),
        last_early=("rated_at", "max"),
        early_active_days=("rated_at", lambda values: values.dt.normalize().nunique()),
    )
    features["sd_early_rating"] = features["sd_early_rating"].fillna(0.0)
    features["log_early_ratings"] = np.log1p(features["early_ratings"])
    features["early_span_days"] = (
        features["last_early"] - features["first_seen"]
    ).dt.total_seconds() / 86_400
    features["first_rating_year"] = features["first_seen"].dt.year

    exposure = early.copy()
    exposure["genre"] = exposure["genres"].fillna(NO_GENRE_LABEL).str.split("|")
    exposure = exposure.explode("genre", ignore_index=True)
    exposure = exposure[exposure["genre"] != NO_GENRE_LABEL]

    features["distinct_genres_early"] = (
        exposure.groupby("userId")["genre"].nunique().reindex(features.index).fillna(0)
    )

    dummies = (
        pd.crosstab(exposure["userId"], exposure["genre"])
        .gt(0)
        .astype(float)
        .reindex(features.index)
        .fillna(0.0)
    )
    reach = dummies.mean()
    dropped = sorted(reach[reach > reach_threshold].index.tolist())
    kept = sorted(reach[reach <= reach_threshold].index.tolist())
    dummies = dummies[kept]
    dummies.columns = [f"genre_{_slug(name)}" for name in dummies.columns]

    features = features.join(dummies)
    features["active_after_window"] = features.index.isin(later_users).astype(int)
    features = features.reset_index()
    return features, list(dummies.columns), dropped


def _slug(name: str) -> str:
    return (
        name.replace("-", "_")
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("'", "")
    )


def load_existing_features(
    path: Path,
    outcome: str | None = None,
    reach_threshold: float = 0.985,
) -> tuple[pd.DataFrame, list[str], list[str], str, list[str]]:
    """Read a feature table that another module already built.

    Using the same matrix that fitted the logistic model makes the comparison
    exact. Nothing is inferred twice and nothing can drift apart.

    The same reach filter the logistic model uses is applied here. A dummy that
    almost every user trips carries almost no variance. Left in, it produces a
    huge unstable coefficient that breaks the comparison.

    Returns the frame, controls, genres, the outcome, and what reach dropped.
    """
    frame = pd.read_csv(path)
    numeric = frame.select_dtypes("number")

    if outcome is None:
        for candidate in OUTCOME_CANDIDATES:
            if candidate in frame.columns:
                outcome = candidate
                break
    if outcome is None or outcome not in frame.columns:
        raise ValueError(
            f"Could not find the outcome column in {path}. "
            f"Pass --outcome with one of: {sorted(numeric.columns)}"
        )

    values = set(pd.unique(frame[outcome].dropna()))
    if not values <= {0, 1, True, False, 0.0, 1.0}:
        raise ValueError(f"Column '{outcome}' is not binary, so it is not an outcome")

    genre_columns = [
        name
        for name in numeric.columns
        if name.startswith(GENRE_PREFIXES) and name != outcome
    ]
    control_columns = [
        name
        for name in numeric.columns
        if name not in genre_columns
        and name != outcome
        and name.lower() not in {"userid", "user_id", "index"}
    ]
    if not genre_columns:
        raise ValueError(
            f"No genre columns in {path}. Expected a prefix from {GENRE_PREFIXES}"
        )

    reach = frame[genre_columns].mean()
    low = 1.0 - reach_threshold
    dropped_reach = sorted(
        reach[(reach > reach_threshold) | (reach < low)].index.tolist()
    )
    genre_columns = [name for name in genre_columns if name not in dropped_reach]
    if not genre_columns:
        raise ValueError(
            f"Every genre in {path} sits outside the reach band. "
            "Raise --reach-threshold."
        )

    frame[outcome] = frame[outcome].astype(int)
    return frame, control_columns, genre_columns, outcome, dropped_reach


def _independent_columns(frame: pd.DataFrame, priority: list[str]) -> list[str]:
    """Keep only columns that add rank, testing them in priority order.

    A genre count control equals the sum of the genre dummies, which makes the
    matrix singular. OLS and the logistic fit resolve a singular matrix in
    different ways, so the two sets of coefficients drift apart by a constant.
    Dropping the dependent column fixes the comparison.

    Genres are tested first, so a redundant control is what gets dropped.
    """
    kept: list[str] = []
    matrix = np.empty((len(frame), 0))
    rank = 0
    for name in priority:
        candidate = np.column_stack([matrix, frame[name].to_numpy(dtype=float)])
        candidate_rank = int(np.linalg.matrix_rank(candidate))
        if candidate_rank > rank:
            kept.append(name)
            matrix = candidate
            rank = candidate_rank
    return kept


def _design_matrix(
    features: pd.DataFrame,
    control_columns: list[str],
    genre_columns: list[str],
    standardize: bool = True,
) -> pd.DataFrame:
    """Controls plus genre dummies, with an intercept.

    Continuous controls are standardized so the fit converges cleanly. Genre
    dummies stay as 0 or 1, so their coefficients read directly in probability
    units.
    """
    ordered: list[str] = []
    for name in control_columns + genre_columns:
        if name not in ordered:
            ordered.append(name)
    design = features[ordered].astype(float).copy()
    design = design.fillna(design.median(numeric_only=True)).fillna(0.0)
    if standardize:
        for column in control_columns:
            spread = design[column].std()
            if spread > 0:
                design[column] = (design[column] - design[column].mean()) / spread
    varying = [name for name in design.columns if design[name].std() > 0]
    design = sm.add_constant(design[varying], has_constant="add")
    priority = (
        ["const"]
        + [name for name in genre_columns if name in varying]
        + [name for name in control_columns if name in varying]
    )
    return design[_independent_columns(design, priority)]


def _fit_logit(endog: pd.Series, exog: pd.DataFrame) -> sm.Logit:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.Logit(endog, exog)
        try:
            return model.fit(disp=0, maxiter=200)
        except Exception:  # noqa: BLE001 - fall back to a slower optimiser
            return model.fit(method="bfgs", disp=0, maxiter=800)


def _holdout_auc(
    features: pd.DataFrame,
    control_columns: list[str],
    genre_columns: list[str],
    outcome: str,
    test_size: float = 0.25,
    seed: int = 42,
) -> float:
    endog = features[outcome]
    exog = _design_matrix(features, control_columns, genre_columns)
    train_x, test_x, train_y, test_y = train_test_split(
        exog, endog, test_size=test_size, random_state=seed, stratify=endog
    )
    result = _fit_logit(train_y, train_x)
    return float(roc_auc_score(test_y, result.predict(test_x)))


def _cv_auc(
    features: pd.DataFrame,
    control_columns: list[str],
    genre_columns: list[str],
    outcome: str,
    folds: int = 5,
    seed: int = 42,
) -> float:
    endog = features[outcome].to_numpy()
    exog = _design_matrix(features, control_columns, genre_columns)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    for train_index, test_index in splitter.split(exog, endog):
        result = _fit_logit(
            pd.Series(endog[train_index]), exog.iloc[train_index].reset_index(drop=True)
        )
        actual = endog[test_index]
        if len(np.unique(actual)) < 2:
            continue
        scores.append(roc_auc_score(actual, result.predict(exog.iloc[test_index])))
    if not scores:
        raise ValueError("Every fold held one outcome class. AUC is undefined.")
    return float(np.mean(scores))


def fit_models(
    features: pd.DataFrame,
    genre_columns: list[str],
    control_columns: list[str] | None = None,
    outcome: str = "active_after_window",
) -> dict[str, object]:
    """Fit logistic and linear models on the same matrix and compare them."""
    control_columns = list(CONTROL_COLUMNS if control_columns is None else control_columns)
    endog = features[outcome].astype(float)
    rate = float(endog.mean())
    if rate <= 0.0 or rate >= 1.0:
        raise ValueError(
            f"Every user has the same outcome (rate {rate:.0%}). "
            "Neither model can be fitted. Shorten the observation window."
        )
    if not genre_columns:
        raise ValueError(
            "No genre survived the reach filter. Raise --reach-threshold."
        )
    full = _design_matrix(features, control_columns, genre_columns)
    dropped_constant = [
        name
        for name in control_columns + genre_columns
        if name not in full.columns and features[name].std() == 0
    ]
    dropped_collinear = [
        name
        for name in control_columns + genre_columns
        if name not in full.columns and name not in dropped_constant
    ]
    genre_columns = list(dict.fromkeys(
        name for name in genre_columns if name in full.columns
    ))
    control_columns = list(dict.fromkeys(
        name for name in control_columns if name in full.columns
    ))
    if not genre_columns:
        raise ValueError("No genre survived the reach filter. Raise --reach-threshold.")
    controls_only = full[["const"] + control_columns]

    logit_full = _fit_logit(endog, full)
    logit_controls = _fit_logit(endog, controls_only)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ols_full = sm.OLS(endog, full).fit(cov_type="HC1")
        ols_controls = sm.OLS(endog, controls_only).fit(cov_type="HC1")

    likelihood_ratio = 2 * (logit_full.llf - logit_controls.llf)
    lr_p = float(stats.chi2.sf(likelihood_ratio, len(genre_columns)))
    f_test = ols_full.f_test(np.eye(len(full.columns))[
        [full.columns.get_loc(name) for name in genre_columns]
    ])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        margins = logit_full.get_margeff(at="overall", method="dydx")

    ame = pd.Series(margins.margeff, index=full.columns[1:])
    ame_p = pd.Series(margins.pvalues, index=full.columns[1:])

    comparison = pd.DataFrame(
        {
            "term": genre_columns,
            "lpm_coef_pp": [ols_full.params[name] * 100 for name in genre_columns],
            "lpm_se_pp": [ols_full.bse[name] * 100 for name in genre_columns],
            "lpm_p": [ols_full.pvalues[name] for name in genre_columns],
            "logit_ame_pp": [ame[name] * 100 for name in genre_columns],
            "logit_p": [ame_p[name] for name in genre_columns],
        }
    )
    comparison["genre"] = [
        name.replace("exposed_", "").replace("genre_", "").replace("_", " ")
        for name in comparison["term"]
    ]
    comparison["same_sign"] = np.sign(comparison["lpm_coef_pp"]) == np.sign(
        comparison["logit_ame_pp"]
    )
    comparison["gap_pp"] = comparison["lpm_coef_pp"] - comparison["logit_ame_pp"]
    comparison = comparison[
        [
            "genre",
            "term",
            "lpm_coef_pp",
            "lpm_se_pp",
            "lpm_p",
            "logit_ame_pp",
            "logit_p",
            "same_sign",
            "gap_pp",
        ]
    ].sort_values("lpm_coef_pp", ascending=False).reset_index(drop=True)

    fitted = ols_full.fittedvalues
    outside = float(((fitted < 0) | (fitted > 1)).mean())
    agreement = float(
        np.corrcoef(comparison["lpm_coef_pp"], comparison["logit_ame_pp"])[0, 1]
    )

    bonferroni = 0.05 / len(genre_columns)
    return {
        "comparison": comparison,
        "logit_full": logit_full,
        "ols_full": ols_full,
        "diagnostics": {
            "users": int(len(features)),
            "outcome_rate": round(float(endog.mean()), 4),
            "genres_tested": len(genre_columns),
        "controls_used": len(control_columns),
        "dropped_no_variance": dropped_constant,
        "dropped_collinear": dropped_collinear,
            "logit_pseudo_r2": round(float(logit_full.prsquared), 4),
            "lpm_r2": round(float(ols_full.rsquared), 4),
            "genre_block_lr_stat": round(float(likelihood_ratio), 3),
            "genre_block_lr_p": round(lr_p, 4),
            "genre_block_f_p": round(float(f_test.pvalue), 4),
            "bonferroni_threshold": round(bonferroni, 5),
            "significant_genres_lpm": int((comparison["lpm_p"] < bonferroni).sum()),
            "significant_genres_logit": int((comparison["logit_p"] < bonferroni).sum()),
            "sign_agreement": round(float(comparison["same_sign"].mean()), 3),
            "coefficient_correlation": round(agreement, 3),
            "max_abs_gap_pp": round(float(comparison["gap_pp"].abs().max()), 3),
            "lpm_fitted_outside_unit_interval": round(outside, 4),
        },
    }


def run_lpm(
    data_dir: Path = MOVIELENS_DIR,
    reports_dir: Path = REPORTS_DIR,
    window_days: int = 30,
    reach_threshold: float = 0.985,
    features_path: Path | None = None,
    outcome: str | None = None,
    rebuild: bool = False,
) -> dict[str, object]:
    """Fit both models, write the comparison, and return the headline numbers.

    By default the module reuses the feature table another module already
    wrote. Sitting both models on one matrix makes the comparison exact. Pass
    rebuild to build features here instead.
    """
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    existing = Path(features_path) if features_path else tables_dir / "user_features.csv"
    dropped: list[str] = []

    if not rebuild and existing.exists():
        features, control_columns, genre_columns, outcome_column, dropped = (
            load_existing_features(existing, outcome, reach_threshold)
        )
        source = str(existing)
    else:
        enriched = prepare_ratings(load_movielens(data_dir))
        features, genre_columns, dropped = build_user_features(
            enriched, window_days=window_days, reach_threshold=reach_threshold
        )
        control_columns = list(CONTROL_COLUMNS)
        outcome_column = "active_after_window"
        source = "rebuilt in cineintel.lpm"
        features.to_csv(tables_dir / "lpm_user_features.csv", index=False)

    fitted = fit_models(features, genre_columns, control_columns, outcome_column)
    comparison = fitted["comparison"]
    kept_genres = comparison["term"].tolist()

    controls_auc_cv = _cv_auc(features, control_columns, [], outcome_column)
    full_auc_cv = _cv_auc(features, control_columns, kept_genres, outcome_column)
    controls_auc_holdout = _holdout_auc(features, control_columns, [], outcome_column)
    full_auc_holdout = _holdout_auc(features, control_columns, kept_genres, outcome_column)

    comparison = _merge_published_logit(comparison, tables_dir / "logit_coefficients.csv")
    comparison.to_csv(tables_dir / "lpm_vs_logit.csv", index=False)
    _plot_comparison(comparison, figures_dir / "lpm_vs_logit.png")

    summary = dict(fitted["diagnostics"])
    summary.update(
        {
            "features_source": source,
            "outcome_column": outcome_column,
            "window_days": window_days,
            "reach_threshold": reach_threshold,
            "genres_dropped_for_reach": dropped,
            "auc_controls_cv": round(controls_auc_cv, 4),
            "auc_full_cv": round(full_auc_cv, 4),
            "auc_delta_cv": round(full_auc_cv - controls_auc_cv, 4),
            "auc_controls_holdout": round(controls_auc_holdout, 4),
            "auc_full_holdout": round(full_auc_holdout, 4),
            "auc_delta_holdout": round(full_auc_holdout - controls_auc_holdout, 4),
        }
    )
    (reports_dir / "lpm_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _merge_published_logit(comparison: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Attach the coefficients an earlier logistic run already wrote.

    This turns the table into a three way check. If the published logistic
    coefficient, the marginal effect, and the linear coefficient all point the
    same way, the story holds whichever model you present.
    """
    path = Path(path)
    if not path.exists():
        return comparison
    try:
        published = pd.read_csv(path)
    except Exception:  # noqa: BLE001 - a malformed side table must not stop the run
        return comparison

    name_column = next(
        (name for name in ("predictor", "term", "variable") if name in published.columns),
        None,
    )
    value_column = next(
        (name for name in ("coefficient", "coef", "estimate") if name in published.columns),
        None,
    )
    if name_column is None or value_column is None:
        return comparison

    lookup = published.set_index(name_column)[value_column]
    merged = comparison.copy()
    merged["published_logit_coef"] = merged["term"].map(lookup)
    if merged["published_logit_coef"].notna().any():
        merged["direction_matches_published"] = np.sign(merged["lpm_coef_pp"]) == np.sign(
            merged["published_logit_coef"]
        )
    else:
        merged = merged.drop(columns=["published_logit_coef"])
    return merged


def _plot_comparison(comparison: pd.DataFrame, output_path: Path) -> None:
    plotted = comparison.sort_values("lpm_coef_pp")
    positions = np.arange(len(plotted))
    errors = 1.96 * plotted["lpm_se_pp"]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.errorbar(
        plotted["lpm_coef_pp"],
        positions,
        xerr=errors,
        fmt="o",
        color="#355C7D",
        ecolor="#8E9AAF",
        capsize=3,
        label="Linear model",
    )
    ax.scatter(
        plotted["logit_ame_pp"],
        positions,
        marker="x",
        color="#C06C84",
        zorder=3,
        label="Logistic marginal effect",
    )
    ax.axvline(0, color="#2F3542", linewidth=1)
    ax.set_yticks(positions, plotted["genre"])
    ax.set(
        title="Genre exposure and continued activity",
        xlabel="Change in probability of later activity (percentage points)",
        ylabel="",
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="cineintel.lpm")
    parser.add_argument("--window-days", type=int, default=30)
    parser.add_argument("--reach-threshold", type=float, default=0.985)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--outcome", type=str, default=None)
    parser.add_argument(
        "--rebuild", action="store_true", help="Build features here instead of reusing"
    )
    args = parser.parse_args(argv)

    summary = run_lpm(
        window_days=args.window_days,
        reach_threshold=args.reach_threshold,
        features_path=args.features,
        outcome=args.outcome,
        rebuild=args.rebuild,
    )
    print("Linear probability model beside the logistic model")
    print(f"  features from        {summary['features_source']}")
    print(f"  outcome column       {summary['outcome_column']}")
    print(f"  users                {summary['users']:,}")
    print(f"  later activity rate  {summary['outcome_rate']:.1%}")
    print(f"  genres tested        {summary['genres_tested']}")
    print(f"  controls used        {summary['controls_used']}")
    if summary["dropped_no_variance"]:
        print(f"  dropped, no variance {', '.join(summary['dropped_no_variance'])}")
    if summary["dropped_collinear"]:
        print(f"  dropped, collinear   {', '.join(summary['dropped_collinear'])}")
    print(f"  AUC controls only    {summary['auc_controls_cv']:.3f} cross validated")
    print(f"  AUC with genre       {summary['auc_full_cv']:.3f} cross validated")
    print(f"  AUC change           {summary['auc_delta_cv']:+.3f}")
    print(f"  genre block p value  {summary['genre_block_lr_p']:.3f} logistic, "
          f"{summary['genre_block_f_p']:.3f} linear")
    print(f"  significant genres   {summary['significant_genres_lpm']} linear, "
          f"{summary['significant_genres_logit']} logistic")
    print(f"  sign agreement       {summary['sign_agreement']:.1%}")
    print(f"  coefficient correlation {summary['coefficient_correlation']:.3f}")
    print(f"  fitted outside 0 to 1   {summary['lpm_fitted_outside_unit_interval']:.1%}")
    print("Table at reports/tables/lpm_vs_logit.csv")


if __name__ == "__main__":
    main()
