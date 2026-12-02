"""Isolated tests for model evaluation and recursive expense forecasting."""

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from database.db import get_transactions, initialize_database, register_user, save_transaction
from forecasting import (
    BASELINE_MODEL,
    FOREST_MODEL,
    LINEAR_MODEL,
    MODEL_NAMES,
    calculate_metrics,
    evaluate_models,
    forecast_future,
    prepare_monthly_expenses,
)


def make_history(values, start="2024-01"):
    index = pd.period_range(start=start, periods=len(values), freq="M")
    return pd.Series(values, index=index, dtype="float64", name="expenses")


class ForecastingTests(unittest.TestCase):
    def test_expense_monthly_series_excludes_current_month_and_fills_gaps(self):
        transactions = pd.DataFrame([
            {"date": "2024-01-05", "type": "Expense", "amount": 10},
            {"date": "2024-03-05", "type": "Expense", "amount": 30},
            {"date": "2024-03-07", "type": "Income", "amount": 500},
            {"date": "2024-04-05", "type": "Expense", "amount": 40},
            {"date": "2024-05-05", "type": "Expense", "amount": 500},
        ])
        series = prepare_monthly_expenses(transactions, as_of="2024-05-15")
        self.assertEqual(series.index.tolist(), list(pd.period_range("2024-01", "2024-04", freq="M")))
        self.assertEqual(series.tolist(), [10, 0, 30, 40])

    def test_all_models_evaluate_chronologically_and_baseline_can_win(self):
        history = make_history([100.0] * 24)
        result = evaluate_models(history)
        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(set(result["metrics"]["Model"]), set(MODEL_NAMES))
        self.assertLess(result["train_end"], result["test_start"])
        expected_best = result["metrics"].sort_values(
            ["MAE", "RMSE"], kind="stable"
        )["Model"].iloc[0]
        self.assertEqual(result["best_model"], expected_best)
        self.assertEqual(result["best_model"], BASELINE_MODEL)
        self.assertEqual(result["metrics"].set_index("Model").loc[BASELINE_MODEL, "MAE"], 0.0)
        self.assertTrue(result["actual_vs_predicted"][list(MODEL_NAMES)].notna().all().all())

    def test_metric_values_and_undefined_r_squared(self):
        scores = calculate_metrics([2, 4, 6], [1, 5, 5])
        self.assertEqual(scores["MAE"], 1.0)
        self.assertEqual(scores["RMSE"], 1.0)
        self.assertAlmostEqual(scores["R2"], 0.625)
        constant_scores = calculate_metrics([5, 5], [4, 6])
        self.assertIsNone(constant_scores["R2"])
        self.assertEqual(calculate_metrics([], [])['MAE'], None)

    def test_first_holdout_forecast_does_not_use_test_targets(self):
        history = make_history([80 + i * 7 + (i % 3) * 5 for i in range(24)])
        original = evaluate_models(history)
        changed = history.copy()
        changed.loc[changed.index >= original["test_start"]] = 1_000_000
        altered = evaluate_models(changed)
        for model_name in MODEL_NAMES:
            self.assertAlmostEqual(
                original["actual_vs_predicted"].iloc[0][model_name],
                altered["actual_vs_predicted"].iloc[0][model_name],
            )

    def test_future_forecasts_are_recursive_and_never_need_future_actuals(self):
        history = make_history([100 + i for i in range(18)])

        class AddOnePerStep:
            def fit(self, features, targets):
                return self

            def predict(self, features):
                return np.asarray([features[0, 0] + 1.0])

        with patch("forecasting._new_model", return_value=AddOnePerStep()):
            future = forecast_future(history, LINEAR_MODEL, 3)
            one_step = forecast_future(history, LINEAR_MODEL, 1)
        self.assertEqual(future["forecast"].tolist(), [118.0, 119.0, 120.0])
        self.assertEqual(future["forecast"].iloc[0], one_step["forecast"].iloc[0])
        self.assertEqual(future["month"].tolist(),
                         [pd.Timestamp("2025-07-01"), pd.Timestamp("2025-08-01"), pd.Timestamp("2025-09-01")])

        baseline = forecast_future(history, BASELINE_MODEL, 4)
        self.assertEqual(baseline["forecast"].tolist(), [117.0] * 4)
        forest = forecast_future(history, FOREST_MODEL, 4)
        self.assertEqual(len(forest), 4)
        self.assertTrue(np.isfinite(forest["forecast"]).all())
        self.assertTrue((forest["forecast"] >= 0).all())

    def test_empty_and_insufficient_history_are_safe(self):
        empty = prepare_monthly_expenses(pd.DataFrame(columns=["date", "type", "amount"]))
        self.assertTrue(empty.empty)
        self.assertEqual(evaluate_models(empty)["status"], "insufficient_history")
        self.assertTrue(forecast_future(empty, BASELINE_MODEL, 3).empty)

        short = make_history([20, 30, 25, 40, 35])
        result = evaluate_models(short)
        self.assertEqual(result["status"], "insufficient_history")
        self.assertIsNone(result["best_model"])
        baseline = forecast_future(short, BASELINE_MODEL, 2)
        self.assertEqual(baseline["forecast"].tolist(), [35.0, 35.0])
        with self.assertRaises(ValueError):
            forecast_future(short, LINEAR_MODEL, 2)
        with self.assertRaises(ValueError):
            forecast_future(short, BASELINE_MODEL, 13)

    def test_two_accounts_forecast_only_their_own_transactions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "forecast_test.sqlite3"
            initialize_database(db_path)
            user_a = register_user("A", "a@example.test", "PasswordA-12345", db_path)["id"]
            user_b = register_user("B", "b@example.test", "PasswordB-12345", db_path)["id"]
            for i, month in enumerate(pd.period_range("2024-01", periods=18, freq="M")):
                for user_id, amount in ((user_a, 100 + i), (user_b, 900 + i * 2)):
                    save_transaction({
                        "id": f"{user_id}-{i}", "date": month.to_timestamp(),
                        "category": "Food", "type": "Expense", "amount": amount,
                    }, user_id=user_id, db_path=db_path)
            rows_a = pd.DataFrame(get_transactions(user_a, db_path))
            rows_b = pd.DataFrame(get_transactions(user_b, db_path))
            series_a = prepare_monthly_expenses(rows_a, as_of="2026-01-01")
            series_b = prepare_monthly_expenses(rows_b, as_of="2026-01-01")
            self.assertEqual(len(series_a), 18)
            self.assertEqual(len(series_b), 18)
            self.assertEqual(series_a.iloc[0], 100)
            self.assertEqual(series_b.iloc[0], 900)
            self.assertNotEqual(series_a.iloc[-1], series_b.iloc[-1])
            self.assertNotEqual(
                evaluate_models(series_a)["actual_vs_predicted"]["Actual"].tolist(),
                evaluate_models(series_b)["actual_vs_predicted"]["Actual"].tolist(),
            )


if __name__ == "__main__":
    unittest.main()
