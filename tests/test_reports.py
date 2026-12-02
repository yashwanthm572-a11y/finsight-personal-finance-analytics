"""Isolated tests for report calculations and account-scoped exports."""

import re
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import String

from database.db import (
    create_goal, get_budgets, get_goals, get_transactions, initialize_database,
    register_user, save_budget, save_transaction,
)
from reports import (
    _income_expense_chart, build_filtered_csv, build_pdf_report,
    filter_report_transactions,
)


def read_uncompressed_pdf_text(pdf_bytes: bytes) -> str:
    streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.DOTALL)
    strings = []
    for stream in streams:
        for raw in re.findall(rb"\(((?:\\.|[^\\)])*)\)\s*Tj", stream):
            value = raw.decode("latin-1")
            value = re.sub(r"\\([\\()])", r"\1", value)
            value = value.replace(r"\n", " ").replace(r"\r", " ")
            strings.append(value)
    return " ".join(strings)


class ReportsTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            {"date": "2026-01-14", "type": "Expense", "category": "Outside", "amount": 10, "note": "excluded"},
            {"date": "2026-01-15", "type": "Income", "category": "Salary", "amount": 10000, "note": "Payday"},
            {"date": "2026-01-31", "type": "Expense", "category": "Food", "amount": 2000, "note": "Groceries"},
            {"date": "2026-02-01", "type": "Expense", "category": "Food", "amount": 2000, "note": "Market"},
            {"date": "2026-02-15", "type": "Expense", "category": "Outside", "amount": 99, "note": "excluded"},
        ])
        self.start = date(2026, 1, 15)
        self.end = date(2026, 2, 14)

    def test_inclusive_range_and_csv_shape_content(self):
        filtered = filter_report_transactions(self.rows, self.start, self.end)
        self.assertEqual(filtered.date.dt.strftime("%Y-%m-%d").tolist(), [
            "2026-01-15", "2026-01-31", "2026-02-01",
        ])
        payload = build_filtered_csv(self.rows, self.start, self.end)
        csv = pd.read_csv(pd.io.common.BytesIO(payload))
        self.assertEqual(csv.columns.tolist(), ["date", "type", "category", "description", "amount"])
        self.assertEqual(csv["description"].tolist(), ["Payday", "Groceries", "Market"])
        self.assertNotIn("id", csv.columns)
        self.assertNotIn("excluded", payload.decode("utf-8"))
        empty_csv = pd.read_csv(pd.io.common.BytesIO(build_filtered_csv(self.rows, date(2027, 1, 1), date(2027, 1, 31))))
        self.assertEqual(empty_csv.columns.tolist(), ["date", "type", "category", "description", "amount"])

    def test_custom_range_pdf_prorates_monthly_allowance_and_goal_snapshot(self):
        pdf = build_pdf_report(
            self.rows, self.start, self.end, {"Food": 3100},
            [{"name": "Emergency fund", "target_amount": 20000, "current_saved": 5000,
              "target_date": "2027-12-01"}],
            generated_on=date(2026, 2, 20),
            budget_source_note="FinSight default category limits are used where no custom limit is saved.",
        )
        self.assertTrue(pdf.startswith(b"%PDF-"))
        text = read_uncompressed_pdf_text(pdf)
        self.assertIn("FinSight Financial Report", text)
        self.assertIn("15 Jan 2026 to 14 Feb 2026", text)
        self.assertIn("Generated: 20 Feb 2026", text)
        self.assertIn("INR 10,000.00", text)
        self.assertIn("Income", text)
        self.assertIn("Expenses", text)
        self.assertIn("Jan 26", text)
        self.assertIn("Feb 26", text)
        self.assertIn("Food", text)
        self.assertIn("Allowance for period", text)
        self.assertIn("prorated by selected calendar days", text)
        self.assertIn("INR 3,250.00", text)  # 17/31 + 14/28 days of a INR 3,100 monthly limit
        self.assertIn("current snapshot as of 20 Feb 2026", text)
        self.assertIn("Emergency fund", text)
        self.assertIn("25.0%", text)
        self.assertIn("Target date", text)

    def test_monthly_pdf_and_empty_data_missing_budgets_goals(self):
        monthly = build_pdf_report(
            self.rows, date(2026, 1, 1), date(2026, 1, 31), {"Food": 8000}, [],
            generated_on=date(2026, 2, 1),
        )
        monthly_text = read_uncompressed_pdf_text(monthly)
        self.assertIn("Monthly report: compares expenses with the full monthly category allowance", monthly_text)
        self.assertIn("INR 8,000.00", monthly_text)

        empty = pd.DataFrame(columns=["date", "type", "category", "amount", "note"])
        empty_pdf = build_pdf_report(
            empty, date(2026, 3, 1), date(2026, 3, 31), {}, [], generated_on=date(2026, 4, 1)
        )
        self.assertTrue(empty_pdf.startswith(b"%PDF-"))
        empty_text = read_uncompressed_pdf_text(empty_pdf)
        self.assertIn("No transaction data is available for this period", empty_text)
        self.assertIn("No expenses were recorded for this period", empty_text)
        self.assertIn("No budget limits are configured", empty_text)
        self.assertIn("No financial goals are recorded", empty_text)
        self.assertIn("Not available", empty_text)

        unavailable = read_uncompressed_pdf_text(build_pdf_report(
            empty, date(2026, 3, 1), date(2026, 3, 31), {}, None, generated_on=date(2026, 4, 1)
        ))
        self.assertIn("Goal information could not be loaded", unavailable)

    def test_two_user_data_isolation_for_csv_and_pdf(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "reports.sqlite3"
            initialize_database(db_path)
            user_a = register_user("A", "a@example.test", "PasswordA-12345", db_path)["id"]
            user_b = register_user("B", "b@example.test", "PasswordB-12345", db_path)["id"]
            save_transaction({"id": "a-row", "date": "2026-01-20", "category": "Food",
                              "type": "Expense", "amount": 125, "note": "A data"}, user_a, db_path)
            save_transaction({"id": "b-row", "date": "2026-01-20", "category": "Rent",
                              "type": "Expense", "amount": 98765, "note": "B secret"}, user_b, db_path)
            save_budget("Food", 500, user_a, db_path)
            save_budget("Rent", 100000, user_b, db_path)
            create_goal(user_a, "A goal", 1000, 250, "2027-01-01", db_path)
            create_goal(user_b, "B secret goal", 2000, 1000, "2027-01-01", db_path)

            start, end = date(2026, 1, 1), date(2026, 1, 31)
            rows_a = pd.DataFrame(get_transactions(user_a, db_path))
            rows_b = pd.DataFrame(get_transactions(user_b, db_path))
            csv_a = build_filtered_csv(rows_a, start, end).decode("utf-8")
            pdf_a = read_uncompressed_pdf_text(build_pdf_report(
                rows_a, start, end, get_budgets(user_a, db_path), get_goals(user_a, db_path),
                generated_on=date(2026, 2, 1),
            ))
            self.assertIn("A data", csv_a)
            self.assertNotIn("B secret", csv_a)
            self.assertIn("125.0", csv_a)
            self.assertNotIn("98765", csv_a)
            self.assertIn("A goal", pdf_a)
            self.assertNotIn("B secret", pdf_a)
            self.assertIn("INR 125.00", pdf_a)
            self.assertNotIn("98,765", pdf_a)

            csv_b = build_filtered_csv(rows_b, start, end).decode("utf-8")
            self.assertIn("B secret", csv_b)
            self.assertNotIn("A data", csv_b)

    def test_invalid_date_range_is_rejected(self):
        with self.assertRaises(ValueError):
            build_filtered_csv(self.rows, self.end, self.start)
        with self.assertRaises(ValueError):
            build_pdf_report(self.rows, self.end, self.start)

    def test_long_range_chart_uses_readable_month_tick_spacing(self):
        months = pd.date_range("2022-01-01", periods=48, freq="MS")
        summary = pd.DataFrame({
            "month": months, "income": [5000.0] * len(months),
            "expenses": [2500.0] * len(months),
        })
        chart = _income_expense_chart(summary)
        labels = [
            item.text for item in chart.contents
            if isinstance(item, String) and re.fullmatch(r"[A-Z][a-z]{2} \d{2}", item.text)
        ]
        self.assertLessEqual(len(labels), 15)
        self.assertEqual(labels[0], "Jan 22")
        self.assertEqual(labels[-1], "Dec 25")


if __name__ == "__main__":
    unittest.main()
