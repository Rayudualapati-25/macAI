"""Approval requests and the audit log, shared by the CLI, the agents and the dashboard."""
from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.errors import NotFoundError
from core.telemetry import project_root, utc_now

AUDIT_PREVIEW_CHARS = 500
# Characters that look like nothing, although Unicode does not count them as control or format characters.
BLANK_LOOKING = frozenset(
    map(chr, (0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, *range(0x180B, 0x1810), 0x2800, 0x3164,
              *range(0xFE00, 0xFE10), 0xFFA0, 0x1D159, *range(0xE0100, 0xE01F0)))
)


@dataclass(frozen=True)
class ApprovalRequest:
    id: int
    run_id: str
    agent: str
    tool: str
    arguments_text: str
    status: str  # pending | approved | denied | expired
    created_at: str
    expires_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _spelled_out(char: str) -> str:
    if char in "\n\t" or (char.isprintable() and char not in BLANK_LOOKING):
        return char
    return f"\\u{ord(char):04x}" if ord(char) <= 0xFFFF else f"\\U{ord(char):08x}"


def _describe_argument(name: str, value: Any) -> str:
    """One line, or a marked line for each line of a longer text, so that code can be read as code."""
    label = json.dumps(name, ensure_ascii=False)
    if isinstance(value, str) and "\n" in value:
        return "\n".join((f"{label}:", *(f"  | {line}" for line in value.split("\n"))))
    return f"{label}: {json.dumps(value, ensure_ascii=False, default=str)}"


def describe_arguments(arguments: dict[str, Any]) -> str:
    """Show the complete arguments, with invisible and direction-changing characters spelled out."""
    shown = "\n".join(_describe_argument(name, value) for name, value in arguments.items())
    return "".join(map(_spelled_out, shown)) or "(nothing)"


class ApprovalStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (project_root() / "monitoring" / "security.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    arguments_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    arguments TEXT NOT NULL,
                    allowed INTEGER NOT NULL,
                    reason TEXT NOT NULL
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def create(
        self, *, agent: str, tool: str, arguments: dict[str, Any], wait_seconds: float, run_id: str = ""
    ) -> ApprovalRequest:
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO approvals (run_id, agent, tool, arguments_text, created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, agent, tool, describe_arguments(arguments), utc_now(), time.time() + wait_seconds),
            )
            new_id = int(cursor.lastrowid or 0)
        return self.get(new_id)

    def get(self, request_id: int) -> ApprovalRequest:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (request_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"No approval request #{request_id}.")
        return ApprovalRequest(**dict(row))

    def pending(self) -> list[ApprovalRequest]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM approvals WHERE status = 'pending' AND expires_at > ? ORDER BY id", (time.time(),)
            ).fetchall()
        return [ApprovalRequest(**dict(row)) for row in rows]

    def decide(self, request_id: int, *, approved: bool) -> ApprovalRequest:
        """Answer a request that is still open. A request can only be answered once."""
        with closing(self._connect()) as conn, conn:
            changed = conn.execute(
                "UPDATE approvals SET status = ? WHERE id = ? AND status = 'pending' AND expires_at > ?",
                ("approved" if approved else "denied", request_id, time.time()),
            ).rowcount
        request = self.get(request_id)
        if not changed:
            raise ValueError(f"Request #{request_id} is no longer open ({request.status}).")
        return request

    def record_answer(self, request_id: int, *, approved: bool) -> ApprovalRequest:
        """Store an answer given in the terminal, where the request was never open to anyone else."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE approvals SET status = ? WHERE id = ? AND status = 'pending'",
                ("approved" if approved else "denied", request_id),
            )
        return self.get(request_id)

    def close(self, request_id: int) -> ApprovalRequest:
        """Stop waiting. Returns the final state, which may be an answer that arrived just in time."""
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE approvals SET status = 'expired' WHERE id = ? AND status = 'pending'", (request_id,))
        return self.get(request_id)

    def close_requests(self, run_ids: Iterable[str]) -> None:
        """Close what these runs still asked for, because they have ended."""
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "UPDATE approvals SET status = 'expired' WHERE run_id = ? AND status = 'pending'",
                [(run_id,) for run_id in run_ids],
            )

    def log(
        self, *, agent: str, tool: str, arguments: dict[str, Any], allowed: bool, reason: str, run_id: str = ""
    ) -> None:
        preview = describe_arguments(arguments)[:AUDIT_PREVIEW_CHARS]
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO audit (at, run_id, agent, tool, arguments, allowed, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (utc_now(), run_id, agent, tool, preview, int(allowed), reason),
            )

    def audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)).fetchall()
        return [{**dict(row), "allowed": bool(row["allowed"])} for row in rows]
