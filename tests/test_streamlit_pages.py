"""Smoke render all six pages from an isolated temporary project copy."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


class StreamlitPagesTests(unittest.TestCase):
    def test_all_pages_render_without_touching_live_database(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project_copy = Path(temp_dir) / "FINSIGHT_2.0"
            project_copy.mkdir()
            for name in ("streamlit_app.py", "fin_assistant.py", "forecasting.py", "financial_analytics.py", "reports.py"):
                shutil.copy2(PROJECT / name, project_copy / name)
            shutil.copytree(PROJECT / "database", project_copy / "database")
            if (PROJECT / ".streamlit").exists():
                shutil.copytree(PROJECT / ".streamlit", project_copy / ".streamlit")

            script = r'''
import json
from database.db import (
    create_goal, get_budgets, get_goals, get_transactions, initialize_database,
    register_user, save_transaction,
)
from streamlit.testing.v1 import AppTest

initialize_database()
user = register_user("UI Tester", "ui@example.test", "StrongPassword-123",)
save_transaction({"id":"test-income", "date":"2026-11-01", "category":"Salary", "type":"Income", "amount":5000}, user["id"])
save_transaction({"id":"test-expense", "date":"2026-11-02", "category":"Food", "type":"Expense", "amount":500}, user["id"])
save_transaction({"id":"test-html", "date":"2026-11-03", "category":"Food", "type":"Expense", "amount":1, "note":"<img src=x onerror=alert(1)>"}, user["id"])
goal_id = create_goal(user["id"], "Test goal", 1000, 100, "2027-01-01")
at = AppTest.from_file("streamlit_app.py", default_timeout=20)
at.session_state["auth_user"] = {"id":user["id"], "display_name":user["display_name"], "email":user["email"]}
pages = ["Overview", "Add transaction", "Insights", "Predictions", "Fin assistant", "Budget"]
rendered = []
overview_text = ""
for page in pages:
    if rendered:
        at.radio(key="nav").set_value(page)
    at.run()
    if at.exception:
        raise AssertionError(f"{page} raised: {at.exception[0].message}")
    rendered.append(page)
    if page == "Overview":
        overview_text = "\n".join(element.value for element in at.markdown)

assert "&lt;img" in overview_text
assert "<img src=x onerror" not in overview_text

# Goal deletion requires an explicit confirmation and supports cancellation.
at.radio(key="nav").set_value("Budget").run()
assert get_budgets(user["id"]) == {}
at.number_input(key=f"b_{user['id']}_Food").set_value(0)
at.button(key=f"save_budgets_{user['id']}").click().run()
assert get_budgets(user["id"])["Food"] == 0
assert any("no monthly limit set" in element.value for element in at.caption)
at.button(key=f"delete_goal_{user['id']}_{goal_id}").click().run()
assert len(get_goals(user["id"])) == 1
at.button(key=f"cancel_delete_goal_{user['id']}_{goal_id}").click().run()
assert len(get_goals(user["id"])) == 1
at.button(key=f"delete_goal_{user['id']}_{goal_id}").click().run()
at.button(key=f"confirm_delete_goal_button_{user['id']}_{goal_id}").click().run()
assert get_goals(user["id"]) == []

# CSV replacement can be cancelled without changing rows, then explicitly confirmed.
uploader = at.file_uploader(key=f"csv_{user['id']}")
uploader.upload("replacement.csv", b"date,category,type,amount,note\n2026-11-04,Food,Expense,77,Replacement\n")
at.run()
before_replace = get_transactions(user["id"])
at.button(key=f"replace_request_{user['id']}").click().run()
assert len(get_transactions(user["id"])) == len(before_replace)
at.button(key=f"replace_cancel_{user['id']}").click().run()
assert len(get_transactions(user["id"])) == len(before_replace)
at.button(key=f"replace_request_{user['id']}").click().run()
at.button(key=f"replace_confirm_{user['id']}").click().run()
assert len(get_transactions(user["id"])) == 1

# Demo reset also requires confirmation and supports cancellation.
at.button(key=f"reset_request_{user['id']}").click().run()
assert len(get_transactions(user["id"])) == 1
at.button(key=f"reset_cancel_{user['id']}").click().run()
assert len(get_transactions(user["id"])) == 1
at.button(key=f"reset_request_{user['id']}").click().run()
at.button(key=f"reset_confirm_{user['id']}").click().run()
assert len(get_transactions(user["id"])) > 1

# Logout clears financial data and credential widget values from the session.
at.session_state["login_password"] = "test-only-secret"
at.button(key="logout").click().run()
assert "auth_user" not in at.session_state
assert at.session_state.get("login_password") != "test-only-secret"

# Empty accounts show an explicit Insights empty state and no empty charts.
empty_user = register_user("Empty User", "empty@example.test", "StrongPassword-456",)
empty_at = AppTest.from_file("streamlit_app.py", default_timeout=20)
empty_at.session_state["auth_user"] = {
    "id":empty_user["id"], "display_name":empty_user["display_name"], "email":empty_user["email"]
}
empty_at.session_state["nav"] = "Insights"
empty_at.run()
if empty_at.exception:
    raise AssertionError(f"Empty Insights raised: {empty_at.exception[0].message}")
assert any("No transactions were recorded" in element.value for element in empty_at.info)
empty_at.radio(key="nav").set_value("Overview").run()
assert any("No transactions yet" in element.value for element in empty_at.info)
empty_at.radio(key="nav").set_value("Predictions").run()
assert any("Add transactions to see model evaluation" in element.value for element in empty_at.info)
print(json.dumps(rendered))
'''
            result = subprocess.run(
                [str(Path(__import__("sys").executable)), "-c", script],
                cwd=project_copy,
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
            self.assertIn('"Fin assistant"', result.stdout)
            self.assertIn('"Budget"', result.stdout)
            self.assertFalse((project_copy / "finsight.db").exists() is False)


if __name__ == "__main__":
    unittest.main()
