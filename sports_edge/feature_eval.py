"""Train-before-test evaluation of diagnostic NBA schedule and form features."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from sports_edge.elo import backtest_games

FEATURES = (
    "elo_logit",
    "rest_advantage",
    "back_to_back_advantage",
    "recent_win_advantage",
    "recent_point_diff_advantage",
)


def _feature_matrix(predictions: pd.DataFrame) -> pd.DataFrame:
    p = predictions["home_win_probability"].clip(1e-6, 1.0 - 1e-6)
    home_n = predictions["home_recent_games"].clip(upper=5) / 5.0
    away_n = predictions["away_recent_games"].clip(upper=5) / 5.0
    return pd.DataFrame({
        "elo_logit": np.log(p / (1.0 - p)),
        "rest_advantage": (predictions["home_rest_days"] - predictions["away_rest_days"]) / 3.0,
        "back_to_back_advantage": (
            predictions["away_back_to_back"].astype(float)
            - predictions["home_back_to_back"].astype(float)
        ),
        "recent_win_advantage": (
            (predictions["home_recent_win_rate"] - 0.5) * home_n
            - (predictions["away_recent_win_rate"] - 0.5) * away_n
        ),
        "recent_point_diff_advantage": (
            predictions["home_recent_point_diff"] * home_n
            - predictions["away_recent_point_diff"] * away_n
        ) / 10.0,
    }, index=predictions.index)[list(FEATURES)]


def _fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1.0,
                  max_iter: int = 100) -> np.ndarray:
    """Fit a small ridge logistic model with Newton steps; intercept is unpenalized."""
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(ridge)
        or ridge < 0
    ):
        raise ValueError("ridge must be a finite nonnegative number.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    x_array = np.asarray(x)
    y_array = np.asarray(y)
    if x_array.ndim != 2 or x_array.shape[0] == 0 or x_array.shape[1] == 0:
        raise ValueError("x must be a nonempty two-dimensional feature matrix.")
    if y_array.ndim != 1 or len(y_array) != x_array.shape[0]:
        raise ValueError("y must be a one-dimensional outcome array matching x.")
    if (
        x_array.dtype.kind == "b"
        or y_array.dtype.kind == "b"
        or any(isinstance(value, (bool, np.bool_)) for value in x_array.flat)
        or any(isinstance(value, (bool, np.bool_)) for value in y_array.flat)
    ):
        raise ValueError("Feature values and outcomes must be numeric, not boolean.")
    try:
        x_array = x_array.astype(float)
        y_array = y_array.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Feature values and outcomes must be numeric.") from exc
    if not np.isfinite(x_array).all():
        raise ValueError("Feature values must all be finite.")
    if not np.isfinite(y_array).all() or not np.isin(y_array, [0.0, 1.0]).all():
        raise ValueError("Outcomes must be finite binary values (0 or 1).")
    if len(np.unique(y_array)) < 2:
        raise ValueError("Training outcomes must contain both classes.")
    x, y = x_array, y_array
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1], dtype=float)
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    for _ in range(max_iter):
        z = np.clip(design @ beta, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        weights = np.maximum(prob * (1.0 - prob), 1e-8)
        gradient = design.T @ (prob - y) + penalty @ beta
        hessian = (design.T * weights) @ design + penalty
        step = np.linalg.solve(hessian + np.eye(len(beta)) * 1e-9, gradient)
        beta -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return beta


def _validated_binary_inputs(probabilities: pd.Series, actuals: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Validate aligned, finite probabilities and binary outcomes."""
    if len(probabilities) == 0 or len(probabilities) != len(actuals):
        raise ValueError("Probabilities and actuals must have the same nonzero length.")
    if probabilities.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Probabilities must be numeric, not boolean.")
    if actuals.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Actual outcomes must be numeric, not boolean.")
    p = pd.to_numeric(probabilities, errors="coerce").astype(float)
    y = pd.to_numeric(actuals, errors="coerce").astype(float)
    if not np.isfinite(p.to_numpy()).all() or ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not np.isfinite(y.to_numpy()).all() or not y.isin([0.0, 1.0]).all():
        raise ValueError("Actual outcomes must be finite binary values (0 or 1).")
    if not p.index.equals(y.index):
        raise ValueError("Probabilities and actuals must have matching indexes.")
    return p, y


def _calibration_table(probabilities: pd.Series, actuals: pd.Series,
                       bins: int = 10) -> pd.DataFrame:
    """Summarize predicted vs observed win rates in fixed probability bins."""
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    p, y = _validated_binary_inputs(probabilities, actuals)
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = pd.cut(p, bins=edges, include_lowest=True, duplicates="drop")
    frame = pd.DataFrame({"bucket": bucket, "probability": p, "actual": y})
    summary = frame.groupby("bucket", observed=False).agg(
        games=("actual", "size"),
        mean_probability=("probability", "mean"),
        observed_rate=("actual", "mean"),
    ).reset_index()
    summary = summary[summary["games"] > 0].copy()
    summary["calibration_gap"] = summary["observed_rate"] - summary["mean_probability"]
    return summary.drop(columns=["bucket"])


def _metrics(probabilities: pd.Series, actuals: pd.Series) -> dict[str, float]:
    probabilities, y = _validated_binary_inputs(probabilities, actuals)
    p = probabilities.clip(1e-15, 1.0 - 1e-15)
    calibration = _calibration_table(p, y)
    ece = float(
        (calibration["games"] * calibration["calibration_gap"].abs()).sum()
        / max(int(calibration["games"].sum()), 1)
    )
    return {
        "accuracy": float(((p >= 0.5).astype(int) == y).mean()),
        "brier_score": float(((p - y) ** 2).mean()),
        "log_loss": float((-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))).mean()),
        "expected_calibration_error": ece,
    }


def _calibration_comparison(baseline: pd.Series, adjusted: pd.Series,
                            actuals: pd.Series) -> pd.DataFrame:
    rows = []
    for name, probabilities in (("Elo", baseline), ("Feature model", adjusted)):
        table = _calibration_table(probabilities, actuals)
        table.insert(0, "model", name)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def _validate_season_selector(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer season.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer season.")
    return int(value)


def evaluate_feature_model(games: pd.DataFrame, test_season: int,
                            ridge: float = 1.0) -> dict[str, Any]:
    """Fit adjustments on seasons before test_season; evaluate once on that season.

    Elo predictions and all diagnostic features are generated chronologically
    from prior completed games. Feature scaling and model coefficients are fit
    only on earlier seasons. The held-out season is never used for fitting.
    """
    test_season = _validate_season_selector(test_season, "test_season")
    if "season" not in games.columns:
        raise ValueError("Historical games must include a season column.")
    historical = backtest_games(games)
    predictions = historical["predictions"].copy()
    if "season" not in predictions:
        raise ValueError("Pregame predictions are missing season labels.")
    training = predictions[predictions["season"] < int(test_season)].copy()
    testing = predictions[predictions["season"] == int(test_season)].copy()
    if len(training) < 100 or testing.empty:
        raise ValueError("Need at least 100 earlier training games and held-out games.")

    train_x = _feature_matrix(training)
    test_x = _feature_matrix(testing)
    y_train = training["actual_home_win"].astype(float).to_numpy()
    y_test = testing["actual_home_win"].astype(float)
    # Ties are excluded from this binary classification fit and its test metrics.
    train_decisive = y_train != 0.5
    test_decisive = y_test != 0.5
    train_x = train_x.loc[train_decisive]
    y_train = y_train[train_decisive]
    test_x = test_x.loc[test_decisive]
    y_test = y_test.loc[test_decisive]
    if len(y_train) < 100 or len(y_test) == 0 or len(np.unique(y_train)) < 2:
        raise ValueError("Need at least 100 decisive training games and decisive test games.")
    for label, matrix in (("training", train_x), ("held-out", test_x)):
        try:
            values = matrix.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label.capitalize()} feature matrix must be numeric.") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"{label.capitalize()} feature matrix contains missing or non-finite values.")

    means = train_x.mean()
    scales = train_x.std(ddof=0).replace(0.0, 1.0)
    x_train = ((train_x - means) / scales).to_numpy(dtype=float)
    x_test = ((test_x - means) / scales).to_numpy(dtype=float)
    coefficients = _fit_logistic(x_train, y_train, ridge=ridge)
    adjusted = 1.0 / (1.0 + np.exp(-np.clip(
        np.column_stack([np.ones(len(x_test)), x_test]) @ coefficients, -30.0, 30.0
    )))
    baseline = testing.loc[test_decisive, "home_win_probability"].astype(float)

    return {
        "test_season": int(test_season),
        "training_games": int(len(y_train)),
        "test_games": int(len(y_test)),
        "baseline": _metrics(baseline, y_test),
        "feature_model": _metrics(pd.Series(adjusted, index=y_test.index), y_test),
        "calibration": _calibration_comparison(
            baseline, pd.Series(adjusted, index=y_test.index), y_test
        ),
        "coefficients": {
            "intercept": float(coefficients[0]),
            **{name: float(value) for name, value in zip(FEATURES, coefficients[1:])},
        },
        "predictions": pd.DataFrame({
            "date": testing.loc[test_decisive, "date"],
            "home_team": testing.loc[test_decisive, "home_team"],
            "away_team": testing.loc[test_decisive, "away_team"],
            "actual_home_win": y_test,
            "baseline_probability": baseline,
            "feature_model_probability": adjusted,
        }, index=y_test.index),
        "method": "Coefficients and scaling fit on earlier seasons only; held-out season evaluated once.",
    }


def _paired_date_bootstrap(predictions: pd.DataFrame, iterations: int = 1000,
                           seed: int = 42) -> dict[str, dict[str, float]]:
    """Estimate paired feature-minus-Elo metric differences by resampling dates.

    Resampling whole dates keeps games played on the same day together. These
    intervals describe historical test-sample uncertainty, not future returns.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 100:
        raise ValueError("iterations must be an integer of at least 100.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    required = {
        "date", "actual_home_win", "baseline_probability", "feature_model_probability"
    }
    if not required.issubset(predictions.columns) or predictions.empty:
        raise ValueError("Predictions must contain dates, outcomes, and both model probabilities.")
    frame = predictions[list(required)].copy()
    if frame["date"].isna().any():
        raise ValueError("Prediction dates must not be missing.")
    parsed_dates = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    if parsed_dates.isna().any():
        raise ValueError("Prediction dates must be valid calendar dates.")
    actual = pd.to_numeric(frame["actual_home_win"], errors="coerce").to_numpy(dtype=float)
    baseline = pd.to_numeric(frame["baseline_probability"], errors="coerce").to_numpy(dtype=float)
    feature = pd.to_numeric(frame["feature_model_probability"], errors="coerce").to_numpy(dtype=float)
    if (
        not np.isfinite(actual).all() or not np.isin(actual, [0.0, 1.0]).all()
        or not np.isfinite(baseline).all() or not np.isfinite(feature).all()
        or ((baseline < 0) | (baseline > 1)).any()
        or ((feature < 0) | (feature > 1)).any()
    ):
        raise ValueError("Bootstrap inputs must be finite binary outcomes and valid probabilities.")
    # Normalize mixed date representations so one calendar day remains one block.
    dates = parsed_dates.dt.strftime("%Y-%m-%d").to_numpy()
    unique_dates = np.unique(dates)
    if len(unique_dates) < 2:
        raise ValueError("At least two distinct test dates are required for date-block bootstrap.")

    eps = 1e-15
    p0 = np.clip(baseline, eps, 1.0 - eps)
    p1 = np.clip(feature, eps, 1.0 - eps)
    loss0 = (p0 - actual) ** 2
    loss1 = (p1 - actual) ** 2
    log0 = -(actual * np.log(p0) + (1.0 - actual) * np.log(1.0 - p0))
    log1 = -(actual * np.log(p1) + (1.0 - actual) * np.log(1.0 - p1))
    acc0 = ((p0 >= 0.5) == actual)
    acc1 = ((p1 >= 0.5) == actual)
    differences = {
        "brier_score": loss1 - loss0,
        "log_loss": log1 - log0,
        "accuracy": acc1.astype(float) - acc0.astype(float),
    }
    date_indices = [np.flatnonzero(dates == day) for day in unique_dates]
    rng = np.random.default_rng(seed)
    output = {}
    for metric, per_game in differences.items():
        samples = np.empty(iterations, dtype=float)
        for index in range(iterations):
            chosen = rng.integers(0, len(date_indices), size=len(date_indices))
            sampled = np.concatenate([date_indices[i] for i in chosen])
            samples[index] = float(np.mean(per_game[sampled]))
        output[metric] = {
            "feature_minus_elo": float(np.mean(per_game)),
            "ci_95_low": float(np.quantile(samples, 0.025)),
            "ci_95_high": float(np.quantile(samples, 0.975)),
        }
    return output


def evaluate_walk_forward(games: pd.DataFrame, first_test_season: int | None = None,
                          ridge: float = 1.0) -> dict[str, Any]:
    """Evaluate successive seasons with expanding, strictly earlier training data.

    Each season gets its own model fitted only on seasons before it. Metrics are
    pooled across all evaluated games as well as reported season by season.
    Seasons without sufficient prior decisive games are skipped.
    """
    if "season" not in games.columns:
        raise ValueError("Historical games must include a season column.")
    if first_test_season is not None:
        first_test_season = _validate_season_selector(first_test_season, "first_test_season")
    seasons = pd.to_numeric(games["season"], errors="coerce").dropna()
    candidates = sorted(int(s) for s in seasons.unique()
                        if first_test_season is None or s >= first_test_season)
    results: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    for season in candidates:
        try:
            result = evaluate_feature_model(games, test_season=season, ridge=ridge)
        except ValueError as exc:
            # A candidate season may have too little prior training data or no
            # decisive held-out games. Skip only these expected data shortages.
            if "Need at least" in str(exc):
                continue
            raise
        results.append(result)
        frame = result["predictions"].copy()
        frame["test_season"] = season
        prediction_frames.append(frame)

    if not results:
        raise ValueError("No test seasons had enough earlier decisive games.")
    pooled = pd.concat(prediction_frames, ignore_index=True)
    season_rows = []
    for result in results:
        season_rows.append({
            "season": result["test_season"],
            "training_games": result["training_games"],
            "test_games": result["test_games"],
            **{f"baseline_{key}": value for key, value in result["baseline"].items()},
            **{f"feature_model_{key}": value for key, value in result["feature_model"].items()},
        })
    actuals = pooled["actual_home_win"]
    return {
        "first_test_season": results[0]["test_season"],
        "last_test_season": results[-1]["test_season"],
        "seasons_tested": len(results),
        "test_games": len(pooled),
        "baseline": _metrics(pooled["baseline_probability"], actuals),
        "feature_model": _metrics(pooled["feature_model_probability"], actuals),
        "calibration": _calibration_comparison(
            pooled["baseline_probability"], pooled["feature_model_probability"], actuals
        ),
        "paired_date_bootstrap": _paired_date_bootstrap(pooled),
        "season_results": pd.DataFrame(season_rows),
        "predictions": pooled,
        "method": "Expanding walk-forward: each season's scaling and coefficients use earlier seasons only.",
    }
