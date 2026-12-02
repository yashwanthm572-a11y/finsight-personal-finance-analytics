"""SQLite persistence and authentication for FinSight."""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "finsight.db"
PASSWORD_ITERATIONS = 600_000
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class DatabaseError(RuntimeError):
    """Raised when a FinSight database operation fails."""


@contextmanager
def _connection(db_path: str | Path | None = None):
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    conn = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError(f"SQLite operation failed: {exc}") from exc
    except Exception:
        if conn is not None:
            conn.rollback()
        raise
    finally:
        if conn is not None:
            conn.close()


def initialize_database(db_path: str | Path | None = None) -> None:
    """Create the schema and safely add ownership/auth columns to older DBs."""
    with _connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                email TEXT UNIQUE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS transactions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL DEFAULT 'local',
                date TEXT NOT NULL,
                category TEXT NOT NULL,
                type TEXT NOT NULL CHECK (type IN ('Income', 'Expense')),
                amount REAL NOT NULL CHECK (amount >= 0),
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                    DEFERRABLE INITIALLY DEFERRED
            );
            CREATE TABLE IF NOT EXISTS budgets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'local',
                category TEXT NOT NULL,
                amount REAL NOT NULL CHECK (amount >= 0),
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, category),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                    DEFERRABLE INITIALLY DEFERRED
            );
            CREATE TABLE IF NOT EXISTS app_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS goals (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 80),
                target_amount REAL NOT NULL CHECK (target_amount > 0),
                current_saved REAL NOT NULL DEFAULT 0 CHECK (current_saved >= 0),
                target_date TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )

        user_cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
        if "password_hash" not in user_cols:
            conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")

        # Older local databases may predate per-user ownership. SQLite's
        # constant default safely assigns all pre-existing rows to the local
        # profile without copying, dropping, or regenerating transaction IDs.
        for table in ("transactions", "budgets"):
            cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            if "user_id" not in cols:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN user_id TEXT NOT NULL DEFAULT 'local'"
                )

        conn.execute(
            "INSERT OR IGNORE INTO users(id, display_name) VALUES (?, ?)",
            ("local", "Local profile"),
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_transactions_user_date ON transactions(user_id, date)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_budgets_user_category ON budgets(user_id, category)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_budgets_user_category_unique "
            "ON budgets(user_id, category)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_users_email_lower ON users(lower(email))"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_goals_user_target_date ON goals(user_id, target_date)"
        )


def _validate_registration(name: str, email: str, password: str) -> tuple[str, str, str]:
    clean_name = str(name).strip()
    clean_email = str(email).strip().lower()
    if not clean_name or len(clean_name) > 80:
        raise ValueError("Enter a name between 1 and 80 characters.")
    if len(clean_email) > 254 or not EMAIL_PATTERN.fullmatch(clean_email):
        raise ValueError("Enter a valid email address.")
    if len(password) < 10 or len(password) > 256:
        raise ValueError("Password must be between 10 and 256 characters.")
    return clean_name, clean_email, password


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS)
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        ).hex()
        return hmac.compare_digest(candidate, digest_hex)
    except (ValueError, TypeError):
        return False


_DUMMY_PASSWORD_HASH = _hash_password("finsight-invalid-login-placeholder")


def register_user(name: str, email: str, password: str,
                  db_path: str | Path | None = None) -> dict[str, Any]:
    """Create an account; the first account atomically claims legacy local data."""
    name, email, password = _validate_registration(name, email, password)
    user_id = str(uuid.uuid4())
    password_hash = _hash_password(password)
    with _connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT 1 FROM users WHERE lower(email) = ?", (email,)
        ).fetchone()
        if existing:
            raise ValueError("An account with that email already exists.")
        registered_count = conn.execute(
            "SELECT COUNT(*) FROM users WHERE id <> 'local' AND email IS NOT NULL"
        ).fetchone()[0]
        claimed = registered_count == 0 and conn.execute(
            "SELECT 1 FROM app_metadata WHERE key = 'legacy_data_claimed_by'"
        ).fetchone() is None
        conn.execute(
            "INSERT INTO users(id, display_name, email, password_hash) VALUES (?, ?, ?, ?)",
            (user_id, name, email, password_hash),
        )
        if claimed:
            conn.execute("UPDATE transactions SET user_id = ? WHERE user_id = 'local'", (user_id,))
            conn.execute("UPDATE budgets SET user_id = ? WHERE user_id = 'local'", (user_id,))
            conn.execute(
                "INSERT INTO app_metadata(key, value) VALUES (?, ?)",
                ("legacy_data_claimed_by", user_id),
            )
    return {"id": user_id, "display_name": name, "email": email,
            "claimed_legacy_data": claimed}


def authenticate_user(email: str, password: str,
                      db_path: str | Path | None = None) -> dict[str, Any] | None:
    normalized_email = str(email).strip().lower()
    with _connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, display_name, email, password_hash FROM users WHERE lower(email) = ?",
            (normalized_email,),
        ).fetchone()
    verified = _verify_password(password, row["password_hash"] if row else _DUMMY_PASSWORD_HASH)
    if row is None or not verified:
        return None
    return {"id": row["id"], "display_name": row["display_name"], "email": row["email"]}


def get_user_by_id(user_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with _connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, display_name, email FROM users WHERE id = ? AND email IS NOT NULL",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def _transaction_values(transaction: Mapping[str, Any], user_id: str) -> tuple[Any, ...]:
    tx_id = str(transaction.get("id") or uuid.uuid4())
    tx_date = transaction["date"]
    if hasattr(tx_date, "isoformat"):
        tx_date = tx_date.isoformat()
    return (tx_id, user_id, str(tx_date), str(transaction["category"]),
            str(transaction["type"]), float(transaction["amount"]),
            str(transaction.get("note") or ""))


def save_transaction(transaction: Mapping[str, Any], user_id: str = "local",
                     db_path: str | Path | None = None) -> str:
    """Insert one transaction for the specified owner; existing IDs are ignored."""
    values = _transaction_values(transaction, user_id)
    with _connection(db_path) as conn:
        conn.execute(
            """INSERT OR IGNORE INTO transactions
               (id, user_id, date, category, type, amount, note)
               VALUES (?, ?, ?, ?, ?, ?, ?)""", values,
        )
    return values[0]


def save_transactions(transactions: Iterable[Mapping[str, Any]], user_id: str = "local",
                      db_path: str | Path | None = None) -> None:
    values = [_transaction_values(row, user_id) for row in transactions]
    with _connection(db_path) as conn:
        conn.executemany(
            """INSERT OR IGNORE INTO transactions
               (id, user_id, date, category, type, amount, note)
               VALUES (?, ?, ?, ?, ?, ?, ?)""", values,
        )


def get_transactions(user_id: str = "local", db_path: str | Path | None = None) -> list[dict[str, Any]]:
    with _connection(db_path) as conn:
        rows = conn.execute(
            """SELECT id, date, category, type, amount, note FROM transactions
               WHERE user_id = ? ORDER BY date, rowid""", (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def update_transaction(transaction_id: str, updates: Mapping[str, Any], user_id: str = "local",
                        db_path: str | Path | None = None) -> bool:
    allowed = {"date", "category", "type", "amount", "note"}
    fields = [(key, updates[key]) for key in updates if key in allowed]
    if not fields:
        return False
    fields = [(key, value.isoformat() if key == "date" and hasattr(value, "isoformat") else value)
              for key, value in fields]
    assignments = ", ".join(f"{key} = ?" for key, _ in fields)
    with _connection(db_path) as conn:
        cursor = conn.execute(
            f"UPDATE transactions SET {assignments} WHERE id = ? AND user_id = ?",
            [value for _, value in fields] + [transaction_id, user_id],
        )
    return cursor.rowcount > 0


def delete_transaction(transaction_id: str, user_id: str = "local",
                       db_path: str | Path | None = None) -> bool:
    with _connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM transactions WHERE id = ? AND user_id = ?", (transaction_id, user_id)
        )
    return cursor.rowcount > 0


def replace_transactions(transactions: Iterable[Mapping[str, Any]], user_id: str = "local",
                         db_path: str | Path | None = None) -> None:
    values = [_transaction_values(row, user_id) for row in transactions]
    with _connection(db_path) as conn:
        conn.execute("DELETE FROM transactions WHERE user_id = ?", (user_id,))
        conn.executemany(
            """INSERT INTO transactions
               (id, user_id, date, category, type, amount, note)
               VALUES (?, ?, ?, ?, ?, ?, ?)""", values,
        )


def get_budgets(user_id: str = "local", db_path: str | Path | None = None) -> dict[str, float]:
    with _connection(db_path) as conn:
        rows = conn.execute(
            "SELECT category, amount FROM budgets WHERE user_id = ? ORDER BY category", (user_id,)
        ).fetchall()
    return {row["category"]: float(row["amount"]) for row in rows}


def save_budget(category: str, amount: float, user_id: str = "local",
                db_path: str | Path | None = None) -> None:
    with _connection(db_path) as conn:
        conn.execute(
            """INSERT INTO budgets(user_id, category, amount) VALUES (?, ?, ?)
               ON CONFLICT(user_id, category) DO UPDATE SET
               amount = excluded.amount, updated_at = CURRENT_TIMESTAMP""",
            (user_id, category, float(amount)),
        )


def save_budgets(budgets: Mapping[str, float], user_id: str = "local",
                 db_path: str | Path | None = None) -> None:
    with _connection(db_path) as conn:
        conn.executemany(
            """INSERT INTO budgets(user_id, category, amount) VALUES (?, ?, ?)
               ON CONFLICT(user_id, category) DO UPDATE SET
               amount = excluded.amount, updated_at = CURRENT_TIMESTAMP""",
            [(user_id, category, float(amount)) for category, amount in budgets.items()],
        )


def delete_budget(category: str, user_id: str = "local", db_path: str | Path | None = None) -> bool:
    with _connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM budgets WHERE user_id = ? AND category = ?", (user_id, category)
        )
    return cursor.rowcount > 0


def _validated_goal(name: Any, target_amount: Any, current_saved: Any,
                    target_date: Any) -> tuple[str, float, float, str]:
    clean_name = str(name).strip()
    if not clean_name or len(clean_name) > 80:
        raise ValueError("Goal name must be between 1 and 80 characters.")
    try:
        target = float(target_amount)
        saved = float(current_saved)
    except (TypeError, ValueError) as exc:
        raise ValueError("Goal amounts must be valid numbers.") from exc
    if not math.isfinite(target) or target <= 0:
        raise ValueError("Target amount must be greater than zero.")
    if not math.isfinite(saved) or saved < 0:
        raise ValueError("Current saved amount cannot be negative.")
    if isinstance(target_date, datetime):
        target_date = target_date.date()
    if isinstance(target_date, date):
        target_date = target_date.isoformat()
    else:
        target_date = str(target_date).strip()
    try:
        target_date = date.fromisoformat(target_date).isoformat()
    except ValueError as exc:
        raise ValueError("Enter a valid target date.") from exc
    return clean_name, target, saved, target_date


def create_goal(user_id: str, name: str, target_amount: Any, current_saved: Any = 0,
                target_date: Any = None, db_path: str | Path | None = None) -> str:
    """Create a goal owned by ``user_id`` and return its ID."""
    if target_date is None:
        raise ValueError("A target date is required.")
    clean_name, target, saved, due = _validated_goal(name, target_amount, current_saved, target_date)
    goal_id = str(uuid.uuid4())
    with _connection(db_path) as conn:
        conn.execute(
            """INSERT INTO goals(id, user_id, name, target_amount, current_saved, target_date)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (goal_id, user_id, clean_name, target, saved, due),
        )
    return goal_id


def get_goals(user_id: str, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return only goals owned by the requested account."""
    with _connection(db_path) as conn:
        rows = conn.execute(
            """SELECT id, user_id, name, target_amount, current_saved, target_date,
                      created_at, updated_at
               FROM goals WHERE user_id = ? ORDER BY target_date, created_at, id""",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def update_goal(goal_id: str, user_id: str, updates: Mapping[str, Any],
                db_path: str | Path | None = None) -> bool:
    """Update editable fields only when the goal belongs to this account."""
    allowed = {"name", "target_amount", "current_saved", "target_date"}
    if not updates or any(key not in allowed for key in updates):
        return False
    with _connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT name, target_amount, current_saved, target_date FROM goals WHERE id = ? AND user_id = ?",
            (goal_id, user_id),
        ).fetchone()
        if row is None:
            return False
        values = dict(row)
        values.update(updates)
        name, target, saved, due = _validated_goal(
            values["name"], values["target_amount"], values["current_saved"], values["target_date"]
        )
        cursor = conn.execute(
            """UPDATE goals SET name = ?, target_amount = ?, current_saved = ?, target_date = ?,
                      updated_at = CURRENT_TIMESTAMP
               WHERE id = ? AND user_id = ?""",
            (name, target, saved, due, goal_id, user_id),
        )
    return cursor.rowcount > 0


def delete_goal(goal_id: str, user_id: str, db_path: str | Path | None = None) -> bool:
    """Delete a goal only when it belongs to this account."""
    with _connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM goals WHERE id = ? AND user_id = ?", (goal_id, user_id))
    return cursor.rowcount > 0
