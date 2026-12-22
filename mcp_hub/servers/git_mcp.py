"""MCP server: git_mcp. Reads status, history and changes of your repositories. It cannot change them."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from automation.daily_brief.config import load_config
from core.git import DIFF, STATUS, is_repository, run_git
from mcp_hub.servers.common import project_root

MAX_CHARS = 12_000


def repositories() -> dict[str, Path]:
    """This project plus every repository directly inside the folders in config/daily_brief.local.json."""
    root = project_root()
    own = {root.name: root} if is_repository(root) else {}
    configured = {
        f"{parent.name}/{folder.name}": folder
        for parent in load_config().project_dirs
        if parent.is_dir()
        for folder in sorted(parent.iterdir())
        if folder.is_dir() and is_repository(folder)
    }
    return {**own, **configured}


def _find(repository: str) -> Path:
    known = repositories()
    if repository not in known:
        raise ValueError(f"Unknown repository '{repository}'. Known: {sorted(known)}")
    return known[repository]


def git_status(repository: str) -> str:
    return run_git(_find(repository), *STATUS, "--short", "--branch")[:MAX_CHARS]


def git_log(repository: str, limit: int = 15) -> str:
    count = max(1, min(int(limit), 100))
    return run_git(_find(repository), "log", f"-n{count}", "--date=short", "--format=%h %ad %s")[:MAX_CHARS]


def git_diff(repository: str, path: str = "") -> str:
    paths = ["--", path] if path else []
    return run_git(_find(repository), *DIFF, *paths)[:MAX_CHARS]


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("git_mcp", log_level="WARNING")

    @mcp.tool()
    def list_repositories() -> list[str]:
        """List the git repositories that can be inspected."""
        return sorted(repositories())

    @mcp.tool(name="git_status")
    def status(repository: str) -> str:
        """Show the current branch and uncommitted files of a repository from list_repositories."""
        return git_status(repository)

    @mcp.tool(name="git_log")
    def log(repository: str, limit: int = 15) -> str:
        """Show recent commits: short hash, date and subject."""
        return git_log(repository, limit)

    @mcp.tool(name="git_diff")
    def diff(repository: str, path: str = "") -> str:
        """Show uncommitted changes, optionally for one file. Long output is cut."""
        return git_diff(repository, path)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
