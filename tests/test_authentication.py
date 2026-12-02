"""Authentication and account-isolation regression tests on temporary SQLite files."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from database.db import (
    authenticate_user,
    get_transactions,
    initialize_database,
    register_user,
    save_transaction,
)


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "auth.sqlite3"
        initialize_database(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_registration_hashes_password_and_login_checks_credentials(self):
        password = "A-Strong-Test-Password-123"
        user = register_user("Test User", "User@Example.Test", password, self.db_path)

        with closing(sqlite3.connect(self.db_path)) as connection:
            stored_hash = connection.execute(
                "SELECT password_hash FROM users WHERE id = ?", (user["id"],)
            ).fetchone()[0]
        self.assertTrue(stored_hash.startswith("pbkdf2_sha256$"))
        self.assertNotEqual(stored_hash, password)
        self.assertNotIn(password, stored_hash)

        authenticated = authenticate_user("user@example.test", password, self.db_path)
        self.assertEqual(authenticated["id"], user["id"])
        self.assertNotIn("password_hash", authenticated)
        self.assertIsNone(authenticate_user("user@example.test", "incorrect", self.db_path))
        self.assertIsNone(authenticate_user("unknown@example.test", password, self.db_path))

    def test_registration_validation_and_duplicate_email(self):
        register_user("First", "first@example.test", "Valid-Password-123", self.db_path)
        with self.assertRaises(ValueError):
            register_user("Duplicate", "FIRST@example.test", "Valid-Password-456", self.db_path)
        with self.assertRaises(ValueError):
            register_user("Name", "not-an-email", "Valid-Password-123", self.db_path)
        with self.assertRaises(ValueError):
            register_user("Name", "second@example.test", "short", self.db_path)

    def test_transaction_queries_are_scoped_to_each_authenticated_account(self):
        user_a = register_user("A", "a@example.test", "Password-A-12345", self.db_path)
        user_b = register_user("B", "b@example.test", "Password-B-12345", self.db_path)
        save_transaction({
            "id": "a-only", "date": "2026-01-10", "category": "Food",
            "type": "Expense", "amount": 25,
        }, user_a["id"], self.db_path)
        save_transaction({
            "id": "b-only", "date": "2026-01-10", "category": "Rent",
            "type": "Expense", "amount": 9000,
        }, user_b["id"], self.db_path)

        rows_a = get_transactions(user_a["id"], self.db_path)
        rows_b = get_transactions(user_b["id"], self.db_path)
        self.assertEqual([row["id"] for row in rows_a], ["a-only"])
        self.assertEqual([row["id"] for row in rows_b], ["b-only"])
        self.assertNotIn("b-only", {row["id"] for row in rows_a})
        self.assertNotIn("a-only", {row["id"] for row in rows_b})


if __name__ == "__main__":
    unittest.main()
