"""Phase 4 — Persistent Personal Intelligence Store (SQLite).

Maintains structured, user-approved knowledge across months of research & engineering:
  - profile_facts : research interests, programming skills, preferences, standing constraints
  - papers        : papers read/tracked with takeaways, status, and BibTeX keys
  - decisions     : architectural & research decisions with rationale and alternatives
  - projects      : active & unfinished projects with next concrete step
  - hypotheses    : falsifiable research hypotheses with status and confidence
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from core.telemetry import project_root, utc_now

PAPER_STATUSES = {"to_read", "reading", "read", "cited"}
PROJECT_STATUSES = {"active", "paused", "unfinished", "completed"}
HYPOTHESIS_STATUSES = {"proposed", "testing", "supported", "refuted", "revised"}


class PersistentMemory:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (project_root() / "memory" / "persistent.db")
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
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS profile_facts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        category TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT 'user',
                        updated_at TEXT NOT NULL,
                        UNIQUE(category, key)
                    );

                    CREATE TABLE IF NOT EXISTS papers (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        cite_key TEXT NOT NULL UNIQUE,
                        title TEXT NOT NULL,
                        authors TEXT NOT NULL DEFAULT '',
                        year TEXT NOT NULL DEFAULT '',
                        url TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'read',
                        takeaways TEXT NOT NULL DEFAULT '',
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS decisions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        topic TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        rationale TEXT NOT NULL DEFAULT '',
                        alternatives TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS projects (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE,
                        status TEXT NOT NULL DEFAULT 'active',
                        summary TEXT NOT NULL,
                        next_step TEXT NOT NULL DEFAULT '',
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS hypotheses (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        topic TEXT NOT NULL,
                        statement TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'proposed',
                        confidence REAL NOT NULL DEFAULT 0.5,
                        notes TEXT NOT NULL DEFAULT '',
                        updated_at TEXT NOT NULL
                    );
                    """
                )

    def set_fact(self, category: str, key: str, value: str, source: str = "user") -> dict[str, Any]:
        if not category.strip() or not key.strip() or not value.strip():
            raise ValueError("category, key, and value must be non-empty.")
        ts = utc_now()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO profile_facts (category, key, value, source, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(category, key) DO UPDATE SET
                        value=excluded.value, source=excluded.source, updated_at=excluded.updated_at
                    """,
                    (category.strip().lower(), key.strip().lower(), value.strip(), source.strip(), ts),
                )
        return {"category": category.strip().lower(), "key": key.strip().lower(), "value": value.strip(), "updated_at": ts}

    def list_facts(self, category: str = "") -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            if category.strip():
                rows = conn.execute(
                    "SELECT * FROM profile_facts WHERE category = ? ORDER BY key", (category.strip().lower(),)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM profile_facts ORDER BY category, key").fetchall()
        return [dict(r) for r in rows]

    def upsert_paper(
        self,
        *,
        cite_key: str,
        title: str,
        authors: str = "",
        year: str = "",
        url: str = "",
        status: str = "read",
        takeaways: str = "",
    ) -> dict[str, Any]:
        if status not in PAPER_STATUSES:
            raise ValueError(f"Invalid paper status '{status}'. Choose from {sorted(PAPER_STATUSES)}")
        ts = utc_now()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO papers (cite_key, title, authors, year, url, status, takeaways, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cite_key) DO UPDATE SET
                        title=excluded.title, authors=excluded.authors, year=excluded.year,
                        url=excluded.url, status=excluded.status, takeaways=excluded.takeaways,
                        updated_at=excluded.updated_at
                    """,
                    (cite_key.strip(), title.strip(), authors.strip(), str(year).strip(), url.strip(), status, takeaways.strip(), ts),
                )
        return {"cite_key": cite_key.strip(), "title": title.strip(), "status": status}

    def record_decision(self, *, topic: str, decision: str, rationale: str = "", alternatives: str = "") -> dict[str, Any]:
        if not topic.strip() or not decision.strip():
            raise ValueError("topic and decision are required.")
        ts = utc_now()
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "INSERT INTO decisions (topic, decision, rationale, alternatives, created_at) VALUES (?, ?, ?, ?, ?)",
                    (topic.strip(), decision.strip(), rationale.strip(), alternatives.strip(), ts),
                )
                did = int(cur.lastrowid)
        return {"id": did, "topic": topic.strip(), "decision": decision.strip(), "created_at": ts}

    def upsert_project(self, *, name: str, summary: str, status: str = "active", next_step: str = "") -> dict[str, Any]:
        if status not in PROJECT_STATUSES:
            raise ValueError(f"Invalid project status '{status}'. Choose from {sorted(PROJECT_STATUSES)}")
        ts = utc_now()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO projects (name, status, summary, next_step, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        status=excluded.status, summary=excluded.summary,
                        next_step=excluded.next_step, updated_at=excluded.updated_at
                    """,
                    (name.strip(), status, summary.strip(), next_step.strip(), ts),
                )
        return {"name": name.strip(), "status": status, "next_step": next_step.strip()}

    def add_hypothesis(
        self,
        *,
        topic: str,
        statement: str,
        status: str = "proposed",
        confidence: float = 0.5,
        notes: str = "",
    ) -> dict[str, Any]:
        if status not in HYPOTHESIS_STATUSES:
            raise ValueError(f"Invalid hypothesis status '{status}'. Choose from {sorted(HYPOTHESIS_STATUSES)}")
        conf = max(0.0, min(1.0, float(confidence)))
        ts = utc_now()
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "INSERT INTO hypotheses (topic, statement, status, confidence, notes, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (topic.strip(), statement.strip(), status, conf, notes.strip(), ts),
                )
                hid = int(cur.lastrowid)
        return {"id": hid, "topic": topic.strip(), "status": status, "confidence": conf}

    def update_hypothesis(
        self,
        hypothesis_id: int,
        *,
        status: str | None = None,
        confidence: float | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        if status is not None and status not in HYPOTHESIS_STATUSES:
            raise ValueError(f"Invalid hypothesis status '{status}'. Choose from {sorted(HYPOTHESIS_STATUSES)}")
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM hypotheses WHERE id = ?", (hypothesis_id,)).fetchone()
            if not row:
                raise ValueError(f"Hypothesis {hypothesis_id} not found.")
            new_status = status or row["status"]
            new_conf = max(0.0, min(1.0, float(confidence))) if confidence is not None else float(row["confidence"])
            new_notes = notes if notes is not None else row["notes"]
            with conn:
                conn.execute(
                    "UPDATE hypotheses SET status = ?, confidence = ?, notes = ?, updated_at = ? WHERE id = ?",
                    (new_status, new_conf, new_notes, utc_now(), hypothesis_id),
                )
        return {"id": hypothesis_id, "status": new_status, "confidence": new_conf}

    def recall(self, query: str, limit: int = 8) -> dict[str, list[dict[str, Any]]]:
        q = f"%{query.strip().lower()}%"
        limit = max(1, min(int(limit), 30))
        with closing(self._connect()) as conn:
            facts = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM profile_facts WHERE LOWER(category) LIKE ? OR LOWER(key) LIKE ? OR LOWER(value) LIKE ? LIMIT ?",
                    (q, q, q, limit),
                )
            ]
            papers = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM papers WHERE LOWER(cite_key) LIKE ? OR LOWER(title) LIKE ? OR LOWER(takeaways) LIKE ? LIMIT ?",
                    (q, q, q, limit),
                )
            ]
            decisions = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM decisions WHERE LOWER(topic) LIKE ? OR LOWER(decision) LIKE ? OR LOWER(rationale) LIKE ? LIMIT ?",
                    (q, q, q, limit),
                )
            ]
            projects = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM projects WHERE LOWER(name) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(next_step) LIKE ? LIMIT ?",
                    (q, q, q, limit),
                )
            ]
            hypotheses = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM hypotheses WHERE LOWER(topic) LIKE ? OR LOWER(statement) LIKE ? OR LOWER(notes) LIKE ? LIMIT ?",
                    (q, q, q, limit),
                )
            ]
        return {
            "facts": facts,
            "papers": papers,
            "decisions": decisions,
            "projects": projects,
            "hypotheses": hypotheses,
        }

    def overview(self) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            counts = {
                table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in ("profile_facts", "papers", "decisions", "projects", "hypotheses")
            }
            active_projects = [
                dict(r) for r in conn.execute("SELECT name, status, next_step FROM projects WHERE status != 'completed' ORDER BY updated_at DESC LIMIT 8")
            ]
            recent_decisions = [
                dict(r) for r in conn.execute("SELECT id, topic, decision, created_at FROM decisions ORDER BY id DESC LIMIT 5")
            ]
        return {"counts": counts, "active_projects": active_projects, "recent_decisions": recent_decisions}
