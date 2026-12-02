"""Tests for user-scoped financial goals and analytics."""

import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from database.db import (
    create_goal,
    delete_goal,
    get_budgets,
    get_goals,
    get_transactions,
    initialize_database,
    register_user,
    save_budget,
    save_transaction,
    update_goal,
)
from financial_analytics import (
    category_expense_totals,
    category_expense_trends,
    filter_transactions,
    monthly_financial_summary,
)


class FinancialFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.sqlite3"
        initialize_database(self.db_path)
        self.user_a = register_user("Alex", "alex@example.test", "LongPassword1!", self.db_path)
        self.user_b = register_user("Blair", "blair@example.test", "OtherPassword2!", self.db_path)
        self.user_a_id = self.user_a["id"]
        self.user_b_id = self.user_b["id"]

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_goal_crud_and_owner_isolation(self):
        goal_a = create_goal(self.user_a_id, "Emergency fund", 10000, 2500,
                             date(2027, 6, 1), self.db_path)
        second_goal_a = create_goal(self.user_a_id, "Travel", 5000, 0,
                                    "2027-12-01", self.db_path)
        goal_b = create_goal(self.user_b_id, "New laptop", 2000, 500,
                             "2027-03-01", self.db_path)

        self.assertEqual({goal["id"] for goal in get_goals(self.user_a_id, self.db_path)},
                         {goal_a, second_goal_a})
        self.assertEqual([goal["id"] for goal in get_goals(self.user_b_id, self.db_path)], [goal_b])
        self.assertFalse(update_goal(goal_a, self.user_b_id, {"current_saved": 9999}, self.db_path))
        self.assertFalse(delete_goal(goal_a, self.user_b_id, self.db_path))
        self.assertTrue(update_goal(goal_a, self.user_a_id, {
            "name": "Emergency reserve", "target_amount": 12000, "current_saved": 4000,
            "target_date": date(2027, 9, 1),
        }, self.db_path))
        updated = next(goal for goal in get_goals(self.user_a_id, self.db_path) if goal["id"] == goal_a)
        self.assertEqual(updated["name"], "Emergency reserve")
        self.assertEqual(updated["target_amount"], 12000)
        self.assertEqual(updated["current_saved"], 4000)
        self.assertEqual(updated["target_date"], "2027-09-01")
        self.assertTrue(delete_goal(second_goal_a, self.user_a_id, self.db_path))
        self.assertEqual(len(get_goals(self.user_a_id, self.db_path)), 1)

    def test_goal_input_validation(self):
        for args in [
            (" ", 100, 0, "2027-01-01"),
            ("Valid", 0, 0, "2027-01-01"),
            ("Valid", 100, -1, "2027-01-01"),
            ("Valid", 100, 0, "not-a-date"),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                create_goal(self.user_a_id, *args, db_path=self.db_path)

    def test_analytics_with_transactions_and_account_isolation(self):
        rows_a = [
            ("a-jan-income", "2027-01-03", "Salary", "Income", 5000),
            ("a-jan-food", "2027-01-10", "Food", "Expense", 1200),
            ("a-feb-income", "2027-02-02", "Salary", "Income", 4000),
            ("a-feb-rent", "2027-02-03", "Rent", "Expense", 2000),
            ("a-old", "2026-12-31", "Food", "Expense", 700),
        ]
        rows_b = [
            ("b-jan-income", "2027-01-03", "Salary", "Income", 1000),
            ("b-jan-food", "2027-01-10", "Food", "Expense", 900),
        ]
        for tx_id, tx_date, category, kind, amount in rows_a:
            save_transaction({"id": tx_id, "date": tx_date, "category": category,
                              "type": kind, "amount": amount}, self.user_a_id, self.db_path)
        for tx_id, tx_date, category, kind, amount in rows_b:
            save_transaction({"id": tx_id, "date": tx_date, "category": category,
                              "type": kind, "amount": amount}, self.user_b_id, self.db_path)

        data_a = pd.DataFrame(get_transactions(self.user_a_id, self.db_path))
        data_b = pd.DataFrame(get_transactions(self.user_b_id, self.db_path))
        summary_a = monthly_financial_summary(data_a, date(2027, 1, 1), date(2027, 2, 28))
        summary_b = monthly_financial_summary(data_b, date(2027, 1, 1), date(2027, 1, 31))
        self.assertEqual(summary_a["income"].tolist(), [5000, 4000])
        self.assertEqual(summary_a["expenses"].tolist(), [1200, 2000])
        self.assertEqual(summary_a["savings"].tolist(), [3800, 2000])
        self.assertAlmostEqual(summary_a["savings_rate"].iloc[0], 0.76)
        self.assertEqual(summary_b["income"].tolist(), [1000])
        self.assertEqual(summary_b["expenses"].tolist(), [900])
        self.assertNotEqual(summary_a["income"].sum(), summary_b["income"].sum())

        filtered_a = filter_transactions(data_a, date(2027, 1, 1), date(2027, 2, 28))
        self.assertEqual(len(filtered_a), 4)
        self.assertEqual(category_expense_totals(filtered_a).to_dict("records"), [
            {"category": "Rent", "expenses": 2000}, {"category": "Food", "expenses": 1200}
        ])
        trends = category_expense_trends(filtered_a)
        self.assertEqual(len(trends), 2)
        self.assertNotIn("b-jan-food", set(filtered_a["id"]))

    def test_analytics_empty_data_and_zero_income(self):
        empty = pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "category": pd.Series(dtype="object"),
            "type": pd.Series(dtype="object"),
            "amount": pd.Series(dtype="float64"),
            "note": pd.Series(dtype="object"),
        })
        summary = monthly_financial_summary(empty, date(2027, 1, 15), date(2027, 3, 1))
        self.assertEqual(len(summary), 3)
        self.assertEqual(summary["income"].tolist(), [0, 0, 0])
        self.assertEqual(summary["expenses"].tolist(), [0, 0, 0])
        self.assertTrue(summary["savings_rate"].isna().all())
        self.assertTrue(category_expense_totals(empty).empty)
        self.assertTrue(category_expense_trends(empty).empty)

        expense_only = pd.DataFrame([{
            "date": "2027-01-05", "category": "Food", "type": "Expense", "amount": 75, "note": ""
        }])
        zero_income_summary = monthly_financial_summary(
            expense_only, date(2027, 1, 1), date(2027, 1, 31)
        )
        self.assertEqual(zero_income_summary["savings"].iloc[0], -75)
        self.assertTrue(pd.isna(zero_income_summary["savings_rate"].iloc[0]))

    def test_repeatable_migration_does_not_change_transactions_or_budgets(self):
        save_transaction({"id": "legacy-row", "date": "2026-12-01", "category": "Food",
                          "type": "Expense", "amount": 10}, "local", self.db_path)
        save_budget("Food", 100, "local", self.db_path)
        before_transactions = get_transactions("local", self.db_path)
        before_budgets = get_budgets("local", self.db_path)

        initialize_database(self.db_path)
        initialize_database(self.db_path)

        self.assertEqual(get_transactions("local", self.db_path), before_transactions)
        self.assertEqual(get_budgets("local", self.db_path), before_budgets)
        self.assertEqual(get_goals(self.user_a_id, self.db_path), [])


if __name__ == "__main__":
    unittest.main()
