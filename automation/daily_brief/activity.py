"""Summarises recent work in project folders. Reads names and git history, never file contents."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

GIT_TIMEOUT_SECONDS = 20
MAX_FILES_SCANNED = 50_000
SKIP_DIRS = frozenset({"node_modules", "venv", "site-packages", "__pycache__", "build", "dist"})


@dataclass(frozen=True)
class ProjectActivity:
    name: str
    commits: tuple[str, ...] = ()
    uncommitted: int = 0
    changed_files: tuple[str, ...] = ()


def _git(repo: Path, *args: str) -> list[str]:
    proc = subprocess.run(
        ["git", "--no-optional-locks", *args], cwd=repo, capture_output=True, text=True,
        timeout=GIT_TIMEOUT_SECONDS, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:200] or "git failed")
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _repo_activity(repo: Path, since: datetime) -> ProjectActivity:
    has_commits = bool(_git(repo, "for-each-ref", "--count=1", "refs/heads"))
    commits = _git(repo, "log", f"--since={since.isoformat()}", "--format=%s") if has_commits else []
    return ProjectActivity(repo.name, commits=tuple(commits), uncommitted=len(_git(repo, "status", "--porcelain")))


def _folder_activity(folder: Path, since: datetime) -> ProjectActivity:
    cutoff = since.timestamp()
    changed: list[tuple[float, str]] = []
    scanned = 0
    for current, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in files:
            scanned += 1
            if scanned > MAX_FILES_SCANNED:
                raise RuntimeError(f"more than {MAX_FILES_SCANNED} files, not fully scanned")
            path = Path(current) / name
            if name.startswith(".") or path.is_symlink():
                continue
            modified = path.stat().st_mtime
            if modified >= cutoff:
                changed.append((modified, path.relative_to(folder).as_posix()))
    return ProjectActivity(folder.name, changed_files=tuple(name for _, name in sorted(changed, reverse=True)))


def collect_activity(project_dirs: tuple[Path, ...], since: datetime) -> tuple[list[ProjectActivity], list[str]]:
    """Each direct subfolder of a project dir counts as one project."""
    active: list[ProjectActivity] = []
    warnings: list[str] = []
    for parent in project_dirs:
        if not parent.is_dir():
            warnings.append(f"Project folder not found: {parent}")
            continue
        for project in sorted(p for p in parent.iterdir() if p.is_dir() and not p.name.startswith(".")):
            try:
                read = _repo_activity if (project / ".git").exists() else _folder_activity
                item = read(project, since)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                warnings.append(f"Could not check {project.name}: {exc}")
                continue
            if item.commits or item.uncommitted or item.changed_files:
                active.append(item)
    return active, warnings
