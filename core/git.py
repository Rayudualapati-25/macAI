"""Read-only git calls.

A repository's own settings can tell git to start other programs: filters, hooks, ssh and more. Git
therefore runs in a sandbox where it cannot start anything, change files or use the network.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

from security.sandbox import READ_ONLY, confine

TIMEOUT_SECONDS = 20
SAFE_OPTIONS = (
    "--work-tree=.",  # a repository may name another folder as its own
    "--no-optional-locks",
    "--no-pager",
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
    "-c", "log.showSignature=false",
    # Git LFS cannot start either. Without these, its "required" setting would stop every check.
    "-c", "filter.lfs.clean=",
    "-c", "filter.lfs.process=",
    "-c", "filter.lfs.required=false",
)
STATUS = ("status", "--ignore-submodules=dirty")
DIFF = ("diff", "--no-ext-diff", "--no-textconv", "--submodule=short", "--ignore-submodules=dirty")


@lru_cache(maxsize=1)
def _git_program() -> str:
    """The real git. /usr/bin/git only finds and starts it, which the sandbox would forbid."""
    proc = subprocess.run(
        ["git", "--exec-path"], cwd="/", capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:200] or "git is not installed")
    return str(Path(proc.stdout.strip()) / "git")


def git_command(*args: str) -> list[str]:
    """The full command for one read-only git call. Run it in the top folder of the repository."""
    return confine([_git_program(), *SAFE_OPTIONS, *args], *READ_ONLY)


def run_git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        git_command(*args),
        cwd=repo, capture_output=True, text=True, errors="replace", timeout=TIMEOUT_SECONDS, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:200] or "git failed")
    return proc.stdout


def is_repository(folder: Path) -> bool:
    return (folder / ".git").exists()
