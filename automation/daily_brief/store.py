"""Remembers which papers were shown and when briefs ran."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

from core.telemetry import project_root


class BriefStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (project_root() / "monitoring" / "daily_brief.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS shown_papers (paper_id TEXT PRIMARY KEY, shown_on TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS brief_runs (day TEXT PRIMARY KEY, ran_at TEXT NOT NULL)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def shown_before(self, day: date) -> frozenset[str]:
        """Papers from earlier days only, so a same-day rerun gives the same brief."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT paper_id FROM shown_papers WHERE shown_on < ?", (day.isoformat(),))
            return frozenset(row[0] for row in rows)

    def mark_shown(self, paper_ids: Iterable[str], day: date) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "INSERT OR IGNORE INTO shown_papers VALUES (?, ?)", [(pid, day.isoformat()) for pid in paper_ids]
            )

    def record_run(self, now: datetime) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO brief_runs VALUES (?, ?)", (now.date().isoformat(), now.isoformat()))

    def last_run_before(self, day: date) -> datetime | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT ran_at FROM brief_runs WHERE day < ? ORDER BY day DESC LIMIT 1", (day.isoformat(),)
            ).fetchone()
        return datetime.fromisoformat(row[0]) if row else None
