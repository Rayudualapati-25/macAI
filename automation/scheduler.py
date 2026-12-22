"""Phase 5 — Native macOS `launchd` Task Scheduler & SQLite Job Registry.

Features:
  - Persists scheduled jobs and run logs cleanly in SQLite (`monitoring/scheduler.db`).
  - Generates valid Apple `launchd` `.plist` files via Python's stdlib `plistlib` into
    `automation/launchd/` (safe staging directory — never modifies `~/Library/LaunchAgents/`
    unless you explicitly call `install_launchd()`).
  - Supports 3 native trigger kinds: `calendar`, `interval`, and `watch_path`.
  - Respects M3 Max unified-memory pressure before running heavy LLM jobs.
"""
from __future__ import annotations

import json
import plistlib
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from automation.workflows import WORKFLOW_REGISTRY, execute_workflow
from core.telemetry import capture_hardware_snapshot, project_root, utc_now

VALID_TRIGGERS = {"calendar", "interval", "watch_path"}
LABEL_PREFIX = "com.personalai"


class TaskScheduler:
    def __init__(
        self,
        db_path: Path | None = None,
        plist_dir: Path | None = None,
        launch_agents_dir: Path | None = None,
    ):
        self.db_path = db_path or (project_root() / "monitoring" / "scheduler.db")
        self.plist_dir = plist_dir or (project_root() / "automation" / "launchd")
        self.launch_agents_dir = launch_agents_dir or (Path.home() / "Library" / "LaunchAgents")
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
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        workflow TEXT NOT NULL,
                        trigger_type TEXT NOT NULL,
                        trigger_config_json TEXT NOT NULL,
                        params_json TEXT NOT NULL DEFAULT '{}',
                        enabled INTEGER NOT NULL DEFAULT 1,
                        skip_under_memory_pressure INTEGER NOT NULL DEFAULT 0,
                        description TEXT NOT NULL DEFAULT '',
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS job_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        duration_seconds REAL NOT NULL,
                        ok INTEGER NOT NULL,
                        skipped INTEGER NOT NULL DEFAULT 0,
                        summary TEXT NOT NULL,
                        error TEXT NOT NULL DEFAULT ''
                    );
                    """
                )

    def upsert_job(
        self,
        *,
        job_id: str,
        workflow: str,
        trigger_type: str,
        trigger_config: dict[str, Any],
        params: dict[str, Any] | None = None,
        enabled: bool = True,
        skip_under_memory_pressure: bool = False,
        description: str = "",
    ) -> dict[str, Any]:
        clean_id = job_id.strip().lower().replace(" ", "_")
        if not clean_id:
            raise ValueError("job_id must be non-empty.")
        if workflow not in WORKFLOW_REGISTRY:
            raise ValueError(f"Unknown workflow '{workflow}'. Available: {sorted(WORKFLOW_REGISTRY)}")
        if trigger_type not in VALID_TRIGGERS:
            raise ValueError(f"Invalid trigger_type '{trigger_type}'. Choose from {sorted(VALID_TRIGGERS)}")
        self._validate_trigger(trigger_type, trigger_config)

        ts = utc_now()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, workflow, trigger_type, trigger_config_json, params_json,
                        enabled, skip_under_memory_pressure, description, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        workflow=excluded.workflow,
                        trigger_type=excluded.trigger_type,
                        trigger_config_json=excluded.trigger_config_json,
                        params_json=excluded.params_json,
                        enabled=excluded.enabled,
                        skip_under_memory_pressure=excluded.skip_under_memory_pressure,
                        description=excluded.description,
                        updated_at=excluded.updated_at
                    """,
                    (
                        clean_id,
                        workflow,
                        trigger_type,
                        json.dumps(trigger_config),
                        json.dumps(params or {}),
                        1 if enabled else 0,
                        1 if skip_under_memory_pressure else 0,
                        description.strip(),
                        ts,
                    ),
                )
        return self.get_job(clean_id)

    @staticmethod
    def _validate_trigger(trigger_type: str, cfg: dict[str, Any]) -> None:
        if trigger_type == "interval":
            secs = int(cfg.get("seconds", 0))
            if secs < 30:
                raise ValueError("interval trigger requires 'seconds' >= 30.")
        elif trigger_type == "calendar":
            hour = int(cfg.get("hour", -1))
            minute = int(cfg.get("minute", -1))
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError("calendar trigger requires 'hour' (0-23) and 'minute' (0-59).")
        elif trigger_type == "watch_path":
            paths = cfg.get("paths") or []
            if not isinstance(paths, list) or not paths:
                raise ValueError("watch_path trigger requires a non-empty 'paths' list.")

    @staticmethod
    def _decode_job(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["trigger_config"] = json.loads(item.pop("trigger_config_json"))
        item["params"] = json.loads(item.pop("params_json"))
        item["enabled"] = bool(item["enabled"])
        item["skip_under_memory_pressure"] = bool(item["skip_under_memory_pressure"])
        item["launchd_label"] = f"{LABEL_PREFIX}.{item['job_id']}"
        return item

    def get_job(self, job_id: str) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            raise KeyError(f"Scheduled job '{job_id}' not found.")
        return self._decode_job(row)

    def list_jobs(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY job_id").fetchall()
        return [self._decode_job(r) for r in rows]

    def seed_default_jobs(self) -> list[dict[str, Any]]:
        """Populate the 3 core M3 Max local automation presets cleanly (idempotent)."""
        root = project_root()
        defaults = [
            dict(
                job_id="knowledge_watcher",
                workflow="ingest_knowledge",
                trigger_type="watch_path",
                trigger_config={"paths": [str(root / "knowledge")], "throttle_seconds": 15},
                params={"use_embeddings": True, "notify": True},
                skip_under_memory_pressure=False,
                description="Auto-index new/updated PDFs and Markdown notes dropped into knowledge/.",
            ),
            dict(
                job_id="system_health_guard",
                workflow="hardware_guard",
                trigger_type="interval",
                trigger_config={"seconds": 1800},
                params={"warn_free_gb": 10.0, "auto_unload": True, "notify": True},
                skip_under_memory_pressure=False,
                description="Every 30 min: monitor M3 Max unified memory and unload idle heavy models if pressured.",
            ),
            dict(
                job_id="morning_research_brief",
                workflow="daily_research_brief",
                trigger_type="calendar",
                trigger_config={"hour": 8, "minute": 0},
                params={"max_papers": 4, "notify": True},
                skip_under_memory_pressure=True,
                description="Daily 08:00 AM: collect recent arXiv papers on your focus topic and save a digest note.",
            ),
        ]
        return [self.upsert_job(**spec) for spec in defaults]

    def build_plist_dict(self, job_id: str, python_bin: str | None = None) -> dict[str, Any]:
        job = self.get_job(job_id)
        root = project_root()
        venv_py = root / ".venv" / "bin" / "python"
        py = python_bin or (str(venv_py) if venv_py.is_file() else sys.executable)
        label = job["launchd_label"]

        plist: dict[str, Any] = {
            "Label": label,
            "WorkingDirectory": str(root),
            "ProgramArguments": [py, "-m", "core.cli", "automate", "schedule", "run", job["job_id"]],
            "EnvironmentVariables": {
                "PERSONAL_AI_ROOT": str(root),
                "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            },
            "StandardOutPath": f"/tmp/{label}.out.log",
            "StandardErrorPath": f"/tmp/{label}.err.log",
        }

        ttype = job["trigger_type"]
        tcfg = job["trigger_config"]
        if ttype == "interval":
            plist["StartInterval"] = int(tcfg["seconds"])
        elif ttype == "calendar":
            cal: dict[str, int] = {"Hour": int(tcfg["hour"]), "Minute": int(tcfg["minute"])}
            if "weekday" in tcfg and tcfg["weekday"] is not None:
                cal["Weekday"] = int(tcfg["weekday"])
            plist["StartCalendarInterval"] = cal
        elif ttype == "watch_path":
            plist["WatchPaths"] = [str(p) for p in tcfg["paths"]]
            plist["ThrottleInterval"] = int(tcfg.get("throttle_seconds", 15))
        return plist

    def render_plists(self, job_id: str | None = None) -> list[str]:
        """Write validated Apple XML `.plist` files into `automation/launchd/`."""
        self.plist_dir.mkdir(parents=True, exist_ok=True)
        jobs = [self.get_job(job_id)] if job_id else [j for j in self.list_jobs() if j["enabled"]]
        written: list[str] = []
        for job in jobs:
            data = self.build_plist_dict(job["job_id"])
            out = self.plist_dir / f"{job['launchd_label']}.plist"
            with out.open("wb") as fh:
                plistlib.dump(data, fh, sort_keys=True)
            written.append(str(out))
        return written

    def install_launchd(self, job_id: str, *, load_now: bool = True) -> dict[str, Any]:
        """Explicitly copy rendered plist into ~/Library/LaunchAgents/ and optionally load via launchctl."""
        paths = self.render_plists(job_id=job_id)
        src = Path(paths[0])
        self.launch_agents_dir.mkdir(parents=True, exist_ok=True)
        dest = self.launch_agents_dir / src.name
        shutil.copy2(src, dest)
        loaded = False
        stderr = ""
        if load_now:
            subprocess.run(["launchctl", "unload", str(dest)], capture_output=True, text=True, check=False)
            proc = subprocess.run(["launchctl", "load", str(dest)], capture_output=True, text=True, check=False)
            loaded = proc.returncode == 0
            stderr = proc.stderr.strip()
        return {"job_id": job_id, "plist_installed": str(dest), "loaded": loaded, "stderr": stderr}

    def uninstall_launchd(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        dest = self.launch_agents_dir / f"{job['launchd_label']}.plist"
        if dest.exists():
            subprocess.run(["launchctl", "unload", str(dest)], capture_output=True, text=True, check=False)
            dest.unlink()
            return {"job_id": job_id, "removed": str(dest)}
        return {"job_id": job_id, "removed": None, "note": "Plist was not installed."}

    def run_job_now(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        started = utc_now()
        t0 = time.perf_counter()

        if job["skip_under_memory_pressure"]:
            hw = capture_hardware_snapshot()
            if hw.memory_pressure_high:
                msg = f"Skipped due to high memory pressure ({hw.estimated_available_memory_gb} GB available)."
                self._record_run(job_id, started, round(time.perf_counter() - t0, 3), ok=True, skipped=True, summary=msg)
                return {"job_id": job_id, "ok": True, "skipped": True, "summary": msg}

        try:
            res = execute_workflow(job["workflow"], job["params"])
            dur = round(time.perf_counter() - t0, 3)
            self._record_run(job_id, started, dur, ok=res.ok, skipped=False, summary=res.summary)
            return {"job_id": job_id, "ok": res.ok, "skipped": False, "duration_seconds": dur, "result": res.to_dict()}
        except Exception as exc:
            dur = round(time.perf_counter() - t0, 3)
            self._record_run(job_id, started, dur, ok=False, skipped=False, summary="Workflow failed.", error=str(exc))
            return {"job_id": job_id, "ok": False, "skipped": False, "duration_seconds": dur, "error": str(exc)}

    def _record_run(
        self,
        job_id: str,
        started_at: str,
        duration_seconds: float,
        *,
        ok: bool,
        skipped: bool,
        summary: str,
        error: str = "",
    ) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO job_runs (job_id, started_at, duration_seconds, ok, skipped, summary, error)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (job_id, started_at, duration_seconds, 1 if ok else 0, 1 if skipped else 0, summary[:2000], error[:1000]),
                )

    def recent_runs(self, job_id: str = "", limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with closing(self._connect()) as conn:
            if job_id.strip():
                rows = conn.execute(
                    "SELECT * FROM job_runs WHERE job_id = ? ORDER BY id DESC LIMIT ?", (job_id.strip(), limit)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM job_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["ok"] = bool(item["ok"])
            item["skipped"] = bool(item["skipped"])
            out.append(item)
        return out
