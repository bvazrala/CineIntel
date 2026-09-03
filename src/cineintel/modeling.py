import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from cineintel.data import load_movielens, prepare_ratings
from cineintel.features import CONTROL_COLUMNS, exposure_columns, user_features
from cineintel.paths import MOVIELENS_DIR, REPORTS_DIR

OUTCOME = "active_after_window"
MIN_VARIATION = 0.05
RANDOM_STATE = 42


def run_activity_models(
    data_dir: Path = MOVIELENS_DIR,
    reports_dir: Path = REPORTS_DIR,
    window_days: int = 30,
    test_size: float = 0.25,
) -> dict[str, object]:
    enriched = prepare_ratings(load_movielens(data_dir))
    features = user_features(enriched, window_days=window_days)
    tables_dir = reports_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(tables_dir / "user_features.csv", index=False)

    result = fit_activity_models(features, test_size=test_size)
    save_model_outputs(result, tables_dir, reports_dir / "figures")
    _write_summary(result, reports_dir / "model_summary.json")
    return result


def _write_summary(result: dict[str, object], output_path: Path) -> None:
    comparison = result["comparison"].set_index("model")["holdout_auc"]
    payload = {
        "train_users": result["train_users"],
        "test_users": result["test_users"],
        "controls": result["controls"],
        "genres_modelled": result["genres"],
        "dropped_predictors": result["dropped_genres"],
        "auc_controls_only": round(float(comparison.iloc[0]), 4),
        "auc_with_genres": round(float(comparison.iloc[1]), 4),
        "auc_gain": round(float(result["auc_gain"]), 4),
        "likelihood_ratio": {
            key: (round(value, 4) if isinstance(value, float) else value)
            for key, value in result["likelihood_ratio"].items()
        },
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def fit_activity_models(
    features: pd.DataFrame,
    test_size: float = 0.25,
    min_variation: float = MIN_VARIATION,
) -> dict[str, object]:
    outcome = features[OUTCOME].astype(int)
    if outcome.nunique() < 2:
        raise ValueError("the outcome must contain both classes")

    genres, dropped = _usable_exposures(features, min_variation)
    controls = [column for column in CONTROL_COLUMNS if features[column].std() > 0]

    scaled = _standardise(features, controls)
    controls, collinear = _independent_columns(scaled, controls)
    genres, genre_collinear = _independent_columns(scaled, genres, anchor=controls)
    dropped.extend(collinear + genre_collinear)

    train_index, test_index = train_test_split(
        features.index,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=outcome,
    )

    baseline = _fit_one(scaled, outcome, controls, train_index, test_index)
    full = _fit_one(scaled, outcome, controls + genres, train_index, test_index)

    statistic = 2 * (full["log_likelihood"] - baseline["log_likelihood"])
    degrees = len(genres)
    p_value = float(chi2.sf(statistic, degrees)) if degrees > 0 else 1.0

    comparison = pd.DataFrame(
        [
            {
                "model": "controls only",
                "predictors": len(controls),
                "holdout_auc": baseline["auc"],
                "pseudo_r_squared": baseline["pseudo_r_squared"],
            },
            {
                "model": "controls plus genre exposure",
                "predictors": len(controls) + len(genres),
                "holdout_auc": full["auc"],
                "pseudo_r_squared": full["pseudo_r_squared"],
            },
        ]
    )

    return {
        "comparison": comparison,
        "coefficients": full["coefficients"],
        "auc_gain": full["auc"] - baseline["auc"],
        "likelihood_ratio": {
            "statistic": float(statistic),
            "degrees_of_freedom": degrees,
            "p_value": p_value,
        },
        "controls": controls,
        "genres": genres,
        "dropped_genres": dropped,
        "train_users": int(len(train_index)),
        "test_users": int(len(test_index)),
    }


def save_model_outputs(
    result: dict[str, object],
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    result["comparison"].to_csv(tables_dir / "logit_model_comparison.csv", index=False)
    result["coefficients"].to_csv(tables_dir / "logit_coefficients.csv", index=False)
    _plot_odds_ratios(result["coefficients"], figures_dir / "logit_odds_ratios.png")


def _independent_columns(
    frame: pd.DataFrame,
    columns: list[str],
    anchor: list[str] | None = None,
) -> tuple[list[str], list[dict[str, object]]]:
    """Keep a maximal linearly independent subset so the design matrix can be inverted."""
    if not columns:
        return [], []
    base = list(anchor or [])
    matrix = np.column_stack(
        [np.ones(len(frame))] + [frame[name].to_numpy(dtype=float) for name in base + columns]
    )
    rank = np.linalg.matrix_rank(matrix)
    _, _, order = qr(matrix, mode="economic", pivoting=True)
    keep_positions = set(order[:rank])
    offset = 1 + len(base)
    kept = [name for index, name in enumerate(columns) if index + offset in keep_positions]
    removed = [
        {"predictor": name, "reason": "linearly dependent on other predictors"}
        for name in columns
        if name not in kept
    ]
    return kept, removed


def _usable_exposures(
    features: pd.DataFrame,
    min_variation: float,
) -> tuple[list[str], list[dict[str, object]]]:
    usable: list[str] = []
    dropped: list[dict[str, object]] = []
    for column in exposure_columns(features):
        rate = float(features[column].mean())
        if min_variation <= rate <= 1 - min_variation:
            usable.append(column)
        else:
            dropped.append({"predictor": column, "exposure_rate": round(rate, 4)})
    return usable, dropped


def _standardise(features: pd.DataFrame, controls: list[str]) -> pd.DataFrame:
    scaled = features.copy()
    for column in controls:
        values = scaled[column].astype(float)
        spread = values.std()
        scaled[column] = (values - values.mean()) / spread if spread > 0 else 0.0
    return scaled


def _fit_one(
    frame: pd.DataFrame,
    outcome: pd.Series,
    predictors: list[str],
    train_index: pd.Index,
    test_index: pd.Index,
) -> dict[str, object]:
    design = sm.add_constant(frame.loc[train_index, predictors].astype(float), has_constant="add")
    model = sm.Logit(outcome.loc[train_index], design).fit(disp=0, maxiter=200)

    test_design = sm.add_constant(
        frame.loc[test_index, predictors].astype(float), has_constant="add"
    )
    predicted = model.predict(test_design)

    intervals = model.conf_int()
    intervals.columns = ["lower", "upper"]
    coefficients = pd.DataFrame(
        {
            "predictor": model.params.index,
            "coefficient": model.params.to_numpy(),
            "std_error": model.bse.to_numpy(),
            "p_value": model.pvalues.to_numpy(),
            "odds_ratio": np.exp(model.params.to_numpy()),
            "odds_ratio_lower": np.exp(intervals["lower"].to_numpy()),
            "odds_ratio_upper": np.exp(intervals["upper"].to_numpy()),
        }
    )
    coefficients["kind"] = [
        "intercept" if name == "const" else ("genre" if name.startswith("exposed_") else "control")
        for name in coefficients["predictor"]
    ]

    return {
        "auc": float(roc_auc_score(outcome.loc[test_index], predicted)),
        "log_likelihood": float(model.llf),
        "pseudo_r_squared": float(model.prsquared),
        "coefficients": coefficients,
    }


def _plot_odds_ratios(coefficients: pd.DataFrame, output_path: Path) -> None:
    plotted = coefficients[coefficients["kind"] != "intercept"].copy()
    plotted = plotted.sort_values("odds_ratio")
    labels = [
        name.replace("exposed_", "").replace("_", " ") for name in plotted["predictor"]
    ]
    positions = range(len(plotted))
    colours = ["#C06C84" if kind == "genre" else "#2F3542" for kind in plotted["kind"]]

    fig, ax = plt.subplots(figsize=(8, max(4.0, 0.32 * len(plotted))))
    ax.axvline(1.0, color="#2F3542", linewidth=1, zorder=1)
    for position, row, colour in zip(positions, plotted.itertuples(), colours):
        ax.plot(
            [row.odds_ratio_lower, row.odds_ratio_upper],
            [position, position],
            color=colour,
            linewidth=1.4,
            zorder=2,
        )
        ax.scatter(row.odds_ratio, position, color=colour, s=32, zorder=3)

    ax.set_yticks(list(positions))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xscale("log")
    ax.set(
        title="Odds of later activity, with 95 percent intervals",
        xlabel="Odds ratio, log scale. Controls are per one standard deviation",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
