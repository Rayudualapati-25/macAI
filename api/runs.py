"""Runs one job at a time in the background and keeps every result.

One at a time, because two jobs would compete for the same model and memory.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import threading
import traceback
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from typing import Any

from core.errors import NotFoundError
from core.orchestrator import RunStopped
from core.telemetry import project_root, utc_now

MAX_WAITING = 10
OPEN_STATUSES = ("queued", "running")


@dataclass(frozen=True)
class RunContext:
    run_id: str
    params: dict[str, Any]
    on_event: Callable[[str, dict[str, Any]], None]
    should_stop: Callable[[], bool]


Job = Callable[[RunContext], dict[str, Any]]


class RunStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (project_root() / "monitoring" / "dashboard.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    params TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    result TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_by_run ON events (run_id);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _change(self, sql: str, values: tuple[Any, ...]) -> int:
        with closing(self._connect()) as conn, conn:
            return conn.execute(sql, values).rowcount

    def create(self, kind: str, title: str, params: dict[str, Any]) -> dict[str, Any]:
        run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
        self._change(
            "INSERT INTO runs (id, kind, title, params, status, created_at) VALUES (?, ?, ?, ?, 'queued', ?)",
            (run_id, kind, title, json.dumps(params), utc_now()),
        )
        return self.get(run_id)

    def get(self, run_id: str) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            events = conn.execute("SELECT at, kind, data FROM events WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()
        if row is None:
            raise NotFoundError(f"There is no run '{run_id}'.")
        return {
            **dict(row),
            "params": json.loads(row["params"]),
            "result": json.loads(row["result"]),
            "events": [{"at": e["at"], "kind": e["kind"], "data": json.loads(e["data"])} for e in events],
        }

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, kind, title, status, created_at, finished_at FROM runs ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def waiting(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM runs WHERE status = 'queued'").fetchone()[0])

    def add_event(self, run_id: str, kind: str, data: dict[str, Any]) -> None:
        self._change(
            "INSERT INTO events (run_id, at, kind, data) VALUES (?, ?, ?, ?)",
            (run_id, utc_now(), kind, json.dumps(data, default=str)),
        )

    def move(self, run_id: str, before: str, after: str) -> bool:
        """Change the status only if it is still `before`, so two threads cannot both do it."""
        finished = utc_now() if after not in OPEN_STATUSES else None
        return bool(
            self._change(
                "UPDATE runs SET status = ?, finished_at = ? WHERE id = ? AND status = ?",
                (after, finished, run_id, before),
            )
        )

    def finish(self, run_id: str, status: str, *, result: dict[str, Any] | None = None, error: str = "") -> None:
        self._change(
            "UPDATE runs SET status = ?, finished_at = ?, result = ?, error = ? WHERE id = ?",
            (status, utc_now(), json.dumps(result or {}, default=str), error, run_id),
        )

    def mark_interrupted(self) -> tuple[str, ...]:
        """Close the runs that nothing works on any more, and say which ones those were."""
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "UPDATE runs SET status = 'interrupted', finished_at = ? WHERE status IN ('queued', 'running') RETURNING id",
                (utc_now(),),
            ).fetchall()
        return tuple(row["id"] for row in rows)


class RunManager:
    def __init__(self, store: RunStore, jobs: Mapping[str, Job]):
        self.store = store
        self._jobs = jobs
        self._queue: Queue[str | None] = Queue()
        self._stops: dict[str, threading.Event] = {}
        self._closing = threading.Event()
        self._worker = threading.Thread(target=self._work, daemon=True, name="personal-ai-runs")

    def start(self) -> tuple[str, ...]:
        """Returns the runs that were cut off when the dashboard last ended."""
        interrupted = self.store.mark_interrupted()
        self._worker.start()
        return interrupted

    def close(self) -> None:
        self._closing.set()
        self._queue.put(None)
        self._worker.join(timeout=5)
        self.store.mark_interrupted()

    def submit(self, kind: str, title: str, params: dict[str, Any]) -> dict[str, Any]:
        if self.store.waiting() >= MAX_WAITING:
            raise ValueError(f"{MAX_WAITING} runs are already waiting. Let some finish first.")
        run = self.store.create(kind, title, params)
        self._stops[run["id"]] = threading.Event()
        self._queue.put(run["id"])
        return self.get(run["id"])

    def get(self, run_id: str) -> dict[str, Any]:
        stop = self._stops.get(run_id)
        run = self.store.get(run_id)
        return {**run, "stopping": run["status"] == "running" and stop is not None and stop.is_set()}

    def stop(self, run_id: str) -> dict[str, Any]:
        run = self.store.get(run_id)
        if run["status"] not in OPEN_STATUSES:
            raise ValueError("This run has already ended.")
        if run_id in self._stops:
            self._stops[run_id].set()
        self.store.move(run_id, "queued", "stopped")
        return self.get(run_id)

    def _work(self) -> None:
        while (run_id := self._queue.get()) is not None and not self._closing.is_set():
            try:
                if self.store.move(run_id, "queued", "running"):
                    self._run(run_id)
            except Exception:  # keep serving later runs even if this one could not be saved
                traceback.print_exc(file=sys.stderr)
            finally:
                self._stops.pop(run_id, None)

    def _run(self, run_id: str) -> None:
        run, stop = self.store.get(run_id), self._stops[run_id]
        context = RunContext(
            run_id=run_id,
            params=run["params"],
            on_event=lambda kind, data: self.store.add_event(run_id, kind, data),
            should_stop=lambda: stop.is_set() or self._closing.is_set(),
        )
        try:
            result = self._jobs[run["kind"]](context)
            self.store.finish(run_id, result["status"], result=result)
        except (RunStopped, InterruptedError):
            self.store.finish(run_id, "stopped" if stop.is_set() else "interrupted")
        except (RuntimeError, ValueError, OSError) as exc:  # these carry messages written for people
            self.store.finish(run_id, "failed", error=str(exc))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self.store.finish(run_id, "failed", error="Something unexpected went wrong. The terminal shows the details.")
