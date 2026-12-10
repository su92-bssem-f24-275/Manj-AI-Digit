"""SQLite persistence for prediction history."""

from __future__ import annotations

import csv
import io
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


@contextmanager
def _connect(database_path: Path | str) -> Iterator[sqlite3.Connection]:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: Path | str) -> None:
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                digit INTEGER NOT NULL CHECK (digit BETWEEN 0 AND 9),
                confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
                input_type TEXT NOT NULL CHECK (input_type IN ('drawn', 'uploaded')),
                created_at TEXT NOT NULL
            )
            """
        )


def add_prediction(
    database_path: Path | str, digit: int, confidence: float, input_type: str
) -> None:
    if digit not in range(10):
        raise ValueError("Digit must be between 0 and 9.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    if input_type not in {"drawn", "uploaded"}:
        raise ValueError("Input type must be 'drawn' or 'uploaded'.")

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO predictions (digit, confidence, input_type, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (digit, confidence, input_type, timestamp),
        )


def get_predictions(database_path: Path | str) -> list[dict[str, object]]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT id, digit, confidence, input_type, created_at "
            "FROM predictions ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def clear_predictions(database_path: Path | str) -> None:
    with _connect(database_path) as connection:
        connection.execute("DELETE FROM predictions")


def export_predictions_csv(database_path: Path | str) -> str:
    rows = get_predictions(database_path)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output, fieldnames=["id", "digit", "confidence", "input_type", "created_at"]
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
