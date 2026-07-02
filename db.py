"""Shared database utilities for I.A.M."""

import sqlite3
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

DB_PATH = "iam_memory.db"


@contextmanager
def get_connection(db_path: str = DB_PATH):
    """Context manager for database connections with auto-commit on success."""
    conn = sqlite3.connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def upsert(db_path: str, table: str, key_col: str, value_col: str,
           key: str, value: str):
    """Insert or update a key-value pair in a table."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(
                f"INSERT INTO {table} ({key_col}, {value_col}) VALUES (?, ?)",
                (key, value),
            )
        except sqlite3.IntegrityError:
            cursor.execute(
                f"UPDATE {table} SET {value_col} = ?, updated_at = CURRENT_TIMESTAMP "
                f"WHERE {key_col} = ?",
                (value, key),
            )


def fetch_single_value(db_path: str, table: str, value_col: str,
                       key_col: str, key: str) -> Optional[str]:
    """Fetch a single value from a table by its key column."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT {value_col} FROM {table} WHERE {key_col} = ?", (key,)
        )
        result = cursor.fetchone()
        return result[0] if result else None


def fetch_key_value_pairs(db_path: str, table: str, key_col: str,
                          value_col: str) -> Dict[str, str]:
    """Fetch all rows from a table as a {key: value} dict."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(f"SELECT {key_col}, {value_col} FROM {table}")
        return {row[0]: row[1] for row in cursor.fetchall()}
