"""Read-only git calls.

A repository's own settings can tell git to start other programs, or to read another folder as if it
were part of the repository. Git therefore runs in a sandbox where it can read the repository and
nothing else of yours, and cannot start anything, change files or use the network.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

from security.sandbox import confine, own_folders_only

TIMEOUT_SECONDS = 20
SYSTEM_SETTINGS = (Path("/private/etc/gitconfig"), Path("/opt/homebrew/etc/gitconfig"), Path("/usr/local/etc/gitconfig"))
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


def git_command(repo: Path, *args: str) -> list[str]:
    """The full command for one read-only git call. Run it in the top folder of that repository."""
    program = _git_program()
    installation = Path(program).parents[2].resolve()  # from <installation>/libexec/git-core/git
    your_settings = (Path.home() / ".gitconfig", Path.home() / ".config" / "git")
    rules = own_folders_only(readable=(repo.resolve(), installation, *your_settings, *SYSTEM_SETTINGS))
    return confine([program, *SAFE_OPTIONS, *args], *rules, "(deny network*)")


def run_git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        git_command(repo, *args),
        cwd=repo, capture_output=True, text=True, errors="replace", timeout=TIMEOUT_SECONDS, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:200] or "git failed")
    return proc.stdout


def is_repository(folder: Path) -> bool:
    """Worktrees and submodules do not count, because their .git is a file that points to another folder."""
    settings = folder / ".git"
    return settings.is_dir() and not settings.is_symlink()
