"""Phase 4 — Episodic Memory (SQLite).

Records cross-session agent runs, outcomes, tools used, lessons learned, and
explicitly tracks failed approaches so agents avoid repeating past mistakes.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from core.telemetry import project_root, utc_now


class EpisodicMemory:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (project_root() / "memory" / "episodic.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS episodes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        run_id TEXT NOT NULL DEFAULT '',
                        goal TEXT NOT NULL,
                        status TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        lessons_json TEXT NOT NULL DEFAULT '[]',
                        failed_approaches_json TEXT NOT NULL DEFAULT '[]',
                        tools_used_json TEXT NOT NULL DEFAULT '[]',
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        model_used TEXT NOT NULL DEFAULT ''
                    );
                    """
                )

    def record_episode(
        self,
        *,
        goal: str,
        status: str,
        summary: str,
        lessons: list[str] | None = None,
        failed_approaches: list[str] | None = None,
        tools_used: list[str] | None = None,
        tags: list[str] | None = None,
        model_used: str = "",
        run_id: str = "",
    ) -> dict[str, Any]:
        if not goal.strip():
            raise ValueError("Episode goal must be non-empty.")
        ts = utc_now()
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO episodes (
                        timestamp, run_id, goal, status, summary,
                        lessons_json, failed_approaches_json, tools_used_json, tags_json, model_used
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        run_id,
                        goal.strip(),
                        status.strip(),
                        summary.strip()[:4000],
                        json.dumps(lessons or []),
                        json.dumps(failed_approaches or []),
                        json.dumps(tools_used or []),
                        json.dumps([t.strip().lower() for t in (tags or []) if t.strip()]),
                        model_used.strip(),
                    ),
                )
                eid = int(cur.lastrowid)
        return {"id": eid, "timestamp": ts, "status": status.strip(), "goal": goal.strip()}

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["lessons"] = json.loads(item.pop("lessons_json") or "[]")
        item["failed_approaches"] = json.loads(item.pop("failed_approaches_json") or "[]")
        item["tools_used"] = json.loads(item.pop("tools_used_json") or "[]")
        item["tags"] = json.loads(item.pop("tags_json") or "[]")
        return item

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM episodes ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._decode(r) for r in rows]

    def search(self, query: str, *, status: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 50))
        tokens = [t.lower() for t in query.strip().split() if len(t) >= 2]
        if not tokens:
            return self.recent(limit=limit)

        with closing(self._connect()) as conn:
            if status:
                rows = conn.execute("SELECT * FROM episodes WHERE status = ? ORDER BY id DESC LIMIT 200", (status,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM episodes ORDER BY id DESC LIMIT 200").fetchall()

        scored: list[tuple[int, dict[str, Any]]] = []
        for row in rows:
            decoded = self._decode(row)
            haystack = " ".join(
                [
                    decoded["goal"],
                    decoded["summary"],
                    " ".join(decoded["lessons"]),
                    " ".join(decoded["failed_approaches"]),
                    " ".join(decoded["tags"]),
                ]
            ).lower()
            hits = sum(1 for tok in tokens if tok in haystack)
            if hits > 0:
                scored.append((hits, decoded))
        scored.sort(key=lambda p: (p[0], p[1]["id"]), reverse=True)
        return [item for _, item in scored[:limit]]

    def failed_approaches(self, topic: str = "", limit: int = 10) -> list[dict[str, Any]]:
        episodes = self.search(topic, limit=limit * 2) if topic.strip() else self.recent(limit=limit * 2)
        out: list[dict[str, Any]] = []
        for ep in episodes:
            if ep["failed_approaches"] or ep["status"] != "completed":
                out.append(
                    {
                        "episode_id": ep["id"],
                        "timestamp": ep["timestamp"],
                        "goal": ep["goal"],
                        "status": ep["status"],
                        "failed_approaches": ep["failed_approaches"],
                        "lessons": ep["lessons"],
                    }
                )
                if len(out) >= limit:
                    break
        return out

    def count(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
