"""Apple Silicon hardware telemetry & SQLite inference metrics logger (Phase 1 + Phase 8 foundation)."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def project_root() -> Path:
    env_root = os.environ.get("PERSONAL_AI_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class HardwareSnapshot:
    os: str
    chip: str
    total_memory_gb: float | None
    estimated_available_memory_gb: float | None
    disk_free_gib: float
    disk_total_gib: float
    memory_pressure_high: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _macos_available_memory_gb() -> float | None:
    """Estimate immediately reclaimable + free unified memory on macOS via vm_stat."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=3)
    except Exception:
        return None
    page_match = re.search(r"page size of (\d+) bytes", out)
    page_size = int(page_match.group(1)) if page_match else 16384
    reclaimable_keys = ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
    total_pages = 0
    for key in reclaimable_keys:
        m = re.search(rf"{re.escape(key)}:\s+(\d+)\.", out)
        if m:
            total_pages += int(m.group(1))
    if total_pages == 0:
        return None
    return round((total_pages * page_size) / (1024**3), 2)


def capture_hardware_snapshot(warn_free_gb: float = 10.0) -> HardwareSnapshot:
    disk = shutil.disk_usage("/")
    chip = platform.processor() or platform.machine()
    total_gb: float | None = None
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip())
        total_gb = round(mem_bytes / (1024**3), 1)
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
    except Exception:
        pass
    avail_gb = _macos_available_memory_gb()
    pressure_high = avail_gb is not None and avail_gb < warn_free_gb
    return HardwareSnapshot(
        os=f"{platform.system()} {platform.mac_ver()[0]}".strip(),
        chip=chip,
        total_memory_gb=total_gb,
        estimated_available_memory_gb=avail_gb,
        disk_free_gib=round(disk.free / (1024**3), 1),
        disk_total_gib=round(disk.total / (1024**3), 1),
        memory_pressure_high=pressure_high,
    )


class MetricsStore:
    """SQLite store for routing decisions, latency, token throughput, and errors."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (project_root() / "monitoring" / "inference_metrics.db")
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
                    CREATE TABLE IF NOT EXISTS inference_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        complexity_score REAL NOT NULL,
                        chosen_tier TEXT NOT NULL,
                        chosen_model TEXT NOT NULL,
                        fallback_used INTEGER NOT NULL DEFAULT 0,
                        prompt_chars INTEGER NOT NULL DEFAULT 0,
                        context_window INTEGER NOT NULL DEFAULT 0,
                        wall_seconds REAL NOT NULL DEFAULT 0.0,
                        ttft_seconds REAL,
                        load_seconds REAL NOT NULL DEFAULT 0.0,
                        prompt_eval_seconds REAL NOT NULL DEFAULT 0.0,
                        prompt_tokens INTEGER NOT NULL DEFAULT 0,
                        output_tokens INTEGER NOT NULL DEFAULT 0,
                        decode_tokens_per_sec REAL,
                        success INTEGER NOT NULL DEFAULT 1,
                        error TEXT NOT NULL DEFAULT '',
                        reasons_json TEXT NOT NULL DEFAULT '[]'
                    );
                    """
                )

    def record(
        self,
        *,
        task_type: str,
        complexity_score: float,
        chosen_tier: str,
        chosen_model: str,
        fallback_used: bool,
        prompt_chars: int,
        context_window: int,
        wall_seconds: float,
        ttft_seconds: float | None = None,
        load_seconds: float = 0.0,
        prompt_eval_seconds: float = 0.0,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        decode_tokens_per_sec: float | None = None,
        success: bool = True,
        error: str = "",
        reasons: list[str] | None = None,
    ) -> int:
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO inference_runs (
                        timestamp, task_type, complexity_score, chosen_tier, chosen_model,
                        fallback_used, prompt_chars, context_window, wall_seconds, ttft_seconds,
                        load_seconds, prompt_eval_seconds, prompt_tokens, output_tokens,
                        decode_tokens_per_sec, success, error, reasons_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        utc_now(),
                        task_type,
                        round(float(complexity_score), 4),
                        chosen_tier,
                        chosen_model,
                        1 if fallback_used else 0,
                        int(prompt_chars),
                        int(context_window),
                        round(float(wall_seconds), 4),
                        round(float(ttft_seconds), 4) if ttft_seconds is not None else None,
                        round(float(load_seconds), 4),
                        round(float(prompt_eval_seconds), 4),
                        int(prompt_tokens),
                        int(output_tokens),
                        round(float(decode_tokens_per_sec), 2) if decode_tokens_per_sec is not None else None,
                        1 if success else 0,
                        error[:1000],
                        json.dumps(reasons or []),
                    ),
                )
                return int(cur.lastrowid)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 200))
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM inference_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["fallback_used"] = bool(item["fallback_used"])
            item["success"] = bool(item["success"])
            item["reasons"] = json.loads(item.pop("reasons_json") or "[]")
            out.append(item)
        return out

    def summary_by_model(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    chosen_tier,
                    chosen_model,
                    COUNT(*) AS calls,
                    SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) AS successes,
                    ROUND(AVG(CASE WHEN success = 1 THEN wall_seconds END), 3) AS avg_wall_seconds,
                    ROUND(AVG(decode_tokens_per_sec), 2) AS avg_decode_tok_s,
                    ROUND(AVG(complexity_score), 3) AS avg_complexity
                FROM inference_runs
                GROUP BY chosen_tier, chosen_model
                ORDER BY calls DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
