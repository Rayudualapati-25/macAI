"""Saves evaluation runs and compares two of them."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from core.errors import NotFoundError
from core.telemetry import project_root


class EvaluationStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (project_root() / "monitoring" / "evaluations.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS evaluations"
                " (id TEXT PRIMARY KEY, started_at TEXT NOT NULL, summary TEXT NOT NULL, results TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO evaluations VALUES (?, ?, ?, ?)",
                (summary["id"], summary["started_at"], json.dumps(summary), json.dumps(results)),
            )

    def get(self, run_id: str) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT summary, results FROM evaluations WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"No evaluation '{run_id}'.")
        return {**json.loads(row["summary"]), "results": json.loads(row["results"])}

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT summary FROM evaluations ORDER BY started_at DESC, rowid DESC LIMIT ?", (max(1, min(limit, 200)),)
            ).fetchall()
        return [json.loads(row["summary"]) for row in rows]


def _rates(run: dict[str, Any]) -> dict[str, float]:
    outcomes: dict[str, list[bool]] = {}
    for result in run["results"]:
        outcomes.setdefault(result["case_id"], []).append(result["passed"])
    return {case: sum(passed) / len(passed) for case, passed in outcomes.items()}


def compare_runs(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    old, new = _rates(before), _rates(after)
    shared = sorted(old.keys() & new.keys())
    return {
        "before": before["id"],
        "after": after["id"],
        "same_suite": before["suite_version"] == after["suite_version"],
        "worse": [c for c in shared if new[c] < old[c]],
        "better": [c for c in shared if new[c] > old[c]],
        "unchanged": sum(1 for c in shared if new[c] == old[c]),
        "note": f"Based on {before['trials']} and {after['trials']} trial(s) per case. Repeat small differences before trusting them.",
    }
