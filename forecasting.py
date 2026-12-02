"""Chronological monthly expense model comparison and forecasting.

The caller supplies transactions for one authenticated user. This module does
not access the database or retain data between calls.
"""

from __future__ import annotations

from datetime import date
from math import ceil, isfinite, sqrt
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


BASELINE_MODEL = "Baseline (last month)"
LINEAR_MODEL = "Linear Regression"
FOREST_MODEL = "Random Forest"
MODEL_NAMES = [BASELINE_MODEL, LINEAR_MODEL, FOREST_MODEL]
LAG_COUNT = 3
MIN_HISTORY_MONTHS = 12
MIN_TRAINING_ROWS = 5
TEST_FRACTION = 0.20


def prepare_monthly_expenses(transactions: pd.DataFrame,
                             as_of: date | str | pd.Timestamp | None = None) -> pd.Series:
    """Aggregate completed-month expense transactions into a monthly series.

    Missing months between the first and last observed expense month are
    treated as zero. The current, potentially incomplete month is excluded.
    """
    result = pd.Series(dtype="float64", name="expenses")
    if transactions.empty:
        return result
    required = {"date", "type", "amount"}
    if not required.issubset(transactions.columns):
        raise ValueError("Transactions must include date, type, and amount columns.")

    data = transactions.loc[transactions["type"] == "Expense", ["date", "amount"]].copy()
    if data.empty:
        return result
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    finite = data["amount"].map(lambda amount: pd.notna(amount) and isfinite(float(amount)))
    data = data.loc[data["date"].notna() & finite & (data["amount"] >= 0)].copy()
    if data.empty:
        return result

    current_month = pd.Period(date.today() if as_of is None else as_of, freq="M")
    data["month"] = data["date"].dt.to_period("M")
    data = data.loc[data["month"] < current_month]
    if data.empty:
        return result

    totals = data.groupby("month")["amount"].sum()
    months = pd.period_range(totals.index.min(), totals.index.max(), freq="M")
    return totals.reindex(months, fill_value=0.0).astype(float).rename("expenses")


def _monthly_series(history: pd.Series) -> pd.Series:
    if history.empty:
        return pd.Series(dtype="float64", name="expenses")
    values = pd.to_numeric(history, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values) & (values >= 0)
    periods = pd.PeriodIndex(history.index, freq="M")[valid]
    clean = pd.Series(values[valid], index=periods, name="expenses").sort_index()
    if clean.empty:
        return pd.Series(dtype="float64", name="expenses")
    clean = clean.groupby(level=0).sum()
    months = pd.period_range(clean.index.min(), clean.index.max(), freq="M")
    return clean.reindex(months, fill_value=0.0).astype(float).rename("expenses")


def _lag_features(values: list[float] | np.ndarray, target_index: int) -> np.ndarray:
    return np.asarray([values[target_index - lag] for lag in range(1, LAG_COUNT + 1)], dtype=float)


def _new_model(model_name: str):
    if model_name == LINEAR_MODEL:
        return LinearRegression()
    if model_name == FOREST_MODEL:
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        )
    raise ValueError(f"Unknown forecasting model: {model_name}")


def calculate_metrics(actual: Any, predicted: Any) -> dict[str, float | None]:
    """Calculate MAE, RMSE, and R2; unavailable scores are returned as None."""
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if len(actual_values) != len(predicted_values) or len(actual_values) == 0:
        return {"MAE": None, "RMSE": None, "R2": None}
    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    actual_values = actual_values[valid]
    predicted_values = predicted_values[valid]
    if len(actual_values) == 0:
        return {"MAE": None, "RMSE": None, "R2": None}
    residuals = actual_values - predicted_values
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(sqrt(np.mean(np.square(residuals))))
    variance = float(np.sum(np.square(actual_values - np.mean(actual_values))))
    r_squared = (float(1.0 - np.sum(np.square(residuals)) / variance)
                 if len(actual_values) >= 2 and variance > 0 else None)
    return {"MAE": mae, "RMSE": rmse, "R2": r_squared}


def _insufficient_result(history: pd.Series, reason: str) -> dict[str, Any]:
    return {
        "status": "insufficient_history",
        "reason": reason,
        "history": history,
        "metrics": pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"]),
        "actual_vs_predicted": pd.DataFrame(
            columns=["month", "Actual", *MODEL_NAMES]
        ),
        "best_model": None,
        "test_start": None,
        "train_end": None,
    }


def evaluate_models(history: pd.Series) -> dict[str, Any]:
    """Evaluate all models using an expanding chronological holdout.

    The last 20% of months (at least two) are evaluated. For each holdout
    month, learned models are fitted only on earlier target months. Lag values
    come from observed months before that forecast origin, so a test month's
    target never enters its own features or training set.
    """
    series = _monthly_series(history)
    if len(series) < MIN_HISTORY_MONTHS:
        return _insufficient_result(
            series,
            f"At least {MIN_HISTORY_MONTHS} completed months are needed to compare models; "
            f"this account has {len(series)}.",
        )

    values = series.to_numpy(dtype=float)
    test_count = max(2, ceil(len(values) * TEST_FRACTION))
    test_start_index = len(values) - test_count
    first_training_rows = test_start_index - LAG_COUNT
    if first_training_rows < MIN_TRAINING_ROWS:
        return _insufficient_result(
            series,
            "There are too few earlier months to train and evaluate all models safely.",
        )

    actuals = values[test_start_index:]
    predictions: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}
    failed_models: set[str] = set()
    for target_index in range(test_start_index, len(values)):
        features = _lag_features(values, target_index)
        predictions[BASELINE_MODEL].append(float(features[0]))
        train_target_indexes = np.arange(LAG_COUNT, target_index)
        x_train = np.vstack([_lag_features(values, idx) for idx in train_target_indexes])
        y_train = values[train_target_indexes]
        for model_name in (LINEAR_MODEL, FOREST_MODEL):
            try:
                model = _new_model(model_name)
                model.fit(x_train, y_train)
                forecast = float(model.predict(features.reshape(1, -1))[0])
                if not isfinite(forecast):
                    raise ValueError("Model returned a non-finite prediction.")
                predictions[model_name].append(max(0.0, forecast))
            except Exception:
                failed_models.add(model_name)
                predictions[model_name].append(float("nan"))

    prediction_frame = pd.DataFrame({
        "month": series.index[test_start_index:].to_timestamp(),
        "Actual": actuals,
        **{name: values for name, values in predictions.items()},
    })
    metric_rows = []
    for model_name in MODEL_NAMES:
        scores = calculate_metrics(actuals, predictions[model_name])
        if model_name in failed_models:
            scores = {"MAE": None, "RMSE": None, "R2": None}
        metric_rows.append({"Model": model_name, **scores})
    metrics = pd.DataFrame(metric_rows)
    valid_metrics = metrics.dropna(subset=["MAE", "RMSE"])
    best_model = (valid_metrics.sort_values(["MAE", "RMSE"], kind="stable")["Model"].iloc[0]
                  if not valid_metrics.empty else None)
    return {
        "status": "evaluated" if best_model else "evaluation_unavailable",
        "reason": None if best_model else "No model produced valid predictions for the holdout period.",
        "history": series,
        "metrics": metrics,
        "actual_vs_predicted": prediction_frame,
        "best_model": best_model,
        "test_start": series.index[test_start_index],
        "train_end": series.index[test_start_index - 1],
    }


def forecast_future(history: pd.Series, model_name: str, horizon: int) -> pd.DataFrame:
    """Forecast future months recursively, using predictions as subsequent lags."""
    try:
        horizon_value = int(horizon)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Forecast horizon must be between 1 and 12 whole months.") from exc
    if (isinstance(horizon, bool) or horizon_value != horizon
            or horizon_value < 1 or horizon_value > 12):
        raise ValueError("Forecast horizon must be between 1 and 12 whole months.")
    series = _monthly_series(history)
    if series.empty:
        return pd.DataFrame(columns=["month", "forecast"])
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown forecasting model: {model_name}")
    if model_name != BASELINE_MODEL and len(series) < MIN_HISTORY_MONTHS:
        raise ValueError(
            f"{model_name} needs at least {MIN_HISTORY_MONTHS} completed months of history."
        )

    recursive_values = series.to_list()
    model = None
    if model_name != BASELINE_MODEL:
        train_target_indexes = np.arange(LAG_COUNT, len(recursive_values))
        x_train = np.vstack([_lag_features(recursive_values, idx) for idx in train_target_indexes])
        y_train = np.asarray(recursive_values, dtype=float)[train_target_indexes]
        model = _new_model(model_name)
        model.fit(x_train, y_train)

    forecasts = []
    for _ in range(horizon_value):
        if model_name == BASELINE_MODEL:
            prediction = recursive_values[-1]
        else:
            feature_row = np.asarray(recursive_values[-1:-LAG_COUNT - 1:-1], dtype=float)
            prediction = float(model.predict(feature_row.reshape(1, -1))[0])
        prediction = max(0.0, prediction) if isfinite(float(prediction)) else 0.0
        forecasts.append(float(prediction))
        recursive_values.append(float(prediction))

    future_months = pd.period_range(series.index[-1] + 1, periods=horizon_value, freq="M")
    return pd.DataFrame({"month": future_months.to_timestamp(), "forecast": forecasts})
