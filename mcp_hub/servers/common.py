"""Shared path boundaries, binary discovery, and helpers for native MCP servers."""
from __future__ import annotations

import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

EXTRA_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local" / "bin"))


def project_root() -> Path:
    env_root = os.environ.get("PERSONAL_AI_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent.parent


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slugify(text: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (cleaned or "untitled")[:max_len].strip("-")


def safe_resolve(
    base_dir: Path,
    relative_path: str,
    *,
    allowed_exts: set[str] | None = None,
    must_exist: bool = False,
    allow_root_empty: bool = False,
) -> Path:
    """Resolve a path strictly inside base_dir, rejecting symlink and traversal escapes."""
    if "\x00" in relative_path:
        raise ValueError("Null byte in path is forbidden.")
    if not relative_path:
        if allow_root_empty:
            return base_dir.resolve()
        raise ValueError("Path must be a non-empty relative path.")
    if relative_path.startswith("/") or relative_path.startswith("~"):
        raise ValueError("Absolute or home-prefixed paths are not permitted; use a relative path.")

    base = base_dir.resolve()
    candidate = (base / relative_path).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"Path escapes allowed directory: {relative_path}")
    if allowed_exts is not None and candidate.suffix.lower() not in allowed_exts:
        raise ValueError(f"Extension '{candidate.suffix}' not allowed. Permitted: {sorted(allowed_exts)}")
    if must_exist and not candidate.exists():
        raise ValueError(f"Path does not exist: {relative_path}")
    return candidate


def find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for directory in EXTRA_BIN_DIRS:
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None
