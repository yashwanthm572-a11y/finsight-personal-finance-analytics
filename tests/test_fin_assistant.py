"""Isolated tests for Fin's deterministic assistant answers."""

import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from database.db import (
    create_goal, get_goals, get_transactions, initialize_database,
    register_user, save_budget, save_transaction,
)
from fin_assistant import fin_reply


AS_OF = date(2026, 11, 15)


def transactions(rows):
    return pd.DataFrame(rows, columns=["date", "category", "type", "amount"])


class FinAssistantTests(unittest.TestCase):
    def setUp(self):
        self.data = transactions([
            ("2026-11-02", "Salary", "Income", 5000),
            ("2026-11-03", "Food", "Expense", 600),
            ("2026-11-04", "Food", "Expense", 200),
            ("2026-11-05", "Transport", "Expense", 100),
            ("2026-10-02", "Salary", "Income", 4500),
            ("2026-10-03", "Food", "Expense", 500),
            ("2026-10-04", "Rent", "Expense", 1000),
        ])

    def reply(self, question, data=None, budgets=None, goals=None):
        return fin_reply(question, self.data if data is None else data, budgets, goals,
                         today=AS_OF, categories=["Food", "Transport", "Rent"])

    def test_monthly_totals_category_and_balance_include_period(self):
        answer = self.reply("income and expenses this month")
        self.assertIn("November 2026 to date", answer)
        self.assertIn("₹5,000", answer)
        self.assertIn("₹900", answer)
        self.assertIn("₹4,100", answer)
        category = self.reply("How much on Food in October 2026?")
        self.assertIn("October 2026", category)
        self.assertIn("₹500", category)
        top = self.reply("highest spending category this month")
        self.assertIn("November 2026 to date", top)
        self.assertIn("Food", top)
        iso_month = self.reply("expense total for 2026-10")
        self.assertIn("October 2026", iso_month)

    def test_budget_usage_and_goal_progress(self):
        budget = self.reply("budget usage for Food this month", budgets={"Food": 1000})
        self.assertIn("November 2026 to date", budget)
        self.assertIn("₹800", budget)
        self.assertIn("₹200 remains", budget)
        goal = self.reply("show goal progress", goals=[{
            "name": "Emergency", "target_amount": 10000, "current_saved": 2500,
            "target_date": "2027-06-01",
        }])
        self.assertIn("as of 15 Nov 2026", goal)
        self.assertIn("25% complete", goal)
        self.assertIn("₹7,500 remaining", goal)

    def test_comparison_empty_unknown_and_sparse_data_are_honest(self):
        comparison = self.reply("compare spending with last month")
        self.assertIn("October 2026 vs November 2026", comparison)
        explicit_comparison = self.reply("compare October 2026 with November 2026")
        self.assertIn("October 2026 vs November 2026", explicit_comparison)
        empty = transactions([])
        answer = self.reply("total expenses this month", data=empty)
        self.assertIn("No transactions", answer)
        self.assertIn("November 2026", answer)
        missing = self.reply("compare spending", data=self.data[self.data.date.str.startswith("2026-11")])
        self.assertIn("no transaction data recorded", missing)
        unsupported = self.reply("what is my credit score")
        self.assertIn("won’t guess", unsupported)
        self.assertIn("November 2026", unsupported)
        annual = self.reply("expenses in 2025")
        self.assertIn("one calendar month at a time", annual)

    def test_empty_budgets_goals_saving_and_anomaly(self):
        no_budget = self.reply("budget status", budgets={})
        self.assertIn("No budgets", no_budget)
        no_goals = self.reply("goal progress", goals=[])
        self.assertIn("no financial goals", no_goals)
        unavailable_goals = self.reply("goal progress", goals=None)
        self.assertIn("can’t access", unavailable_goals)
        suggestion = self.reply("give me a saving suggestion")
        self.assertIn("November 2026 to date", suggestion)
        no_history = self.reply("unusual spending", data=transactions([]))
        self.assertIn("November 2026", no_history)

    def test_database_data_and_goals_are_account_scoped(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "isolated.sqlite3"
            initialize_database(path)
            a = register_user("A", "a@example.test", "PasswordA-12345", path)["id"]
            b = register_user("B", "b@example.test", "PasswordB-12345", path)["id"]
            save_transaction({"id": "a-nov", "date": "2026-11-03", "category": "Food",
                              "type": "Expense", "amount": 123}, a, path)
            save_transaction({"id": "b-nov", "date": "2026-11-03", "category": "Rent",
                              "type": "Expense", "amount": 9999}, b, path)
            save_budget("Food", 500, a, path)
            create_goal(a, "A goal", 1000, 100, "2027-01-01", path)
            rows_a = pd.DataFrame(get_transactions(a, path))
            rows_b = pd.DataFrame(get_transactions(b, path))
            answer_a = self.reply("total expenses this month", rows_a,
                                  {"Food": 500}, get_goals(a, path))
            answer_b = self.reply("total expenses this month", rows_b,
                                  {}, get_goals(b, path))
            self.assertIn("₹123", answer_a)
            self.assertNotIn("9999", answer_a)
            self.assertIn("₹9,999", answer_b)
            self.assertNotIn("A goal", " ".join(get_goals(b, path)))
            self.assertEqual(answer_a.count("₹"), 1)

    def test_forecast_requires_history_then_names_forecast_month(self):
        sparse = transactions([("2026-10-05", "Food", "Expense", 100)])
        answer = self.reply("forecast next month", data=sparse)
        self.assertIn("only 1 completed months", answer)
        monthly = []
        for month in pd.period_range("2025-01", "2026-10", freq="M"):
            monthly.append((month.to_timestamp().strftime("%Y-%m-%d"), "Food", "Expense", 100 + month.month))
        history = transactions(monthly)
        answer = self.reply("forecast", data=history)
        self.assertIn("November 2026", answer)
        self.assertIn("completed-month history through October 2026", answer)


if __name__ == "__main__":
    unittest.main()
