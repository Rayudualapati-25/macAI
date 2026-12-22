"""Native MCP Server 2/5: terminal_mcp — Strictly allowlisted command execution (no shell=True)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.git import DIFF, STATUS, git_command
from mcp_hub.servers.common import find_binary, project_root

# Explicit command registry: name -> (binary, fixed_args, allow_extra_safe_args)
ALLOWLIST: dict[str, tuple[str, list[str], bool]] = {
    "git_status": ("git", [*STATUS, "--short"], False),
    "git_log": ("git", ["log", "-n", "15", "--oneline"], False),
    "git_diff_stat": ("git", [*DIFF, "--stat"], False),
    "git_branch": ("git", ["branch", "-a"], False),
    "ollama_list": ("ollama", ["list"], False),
    "ollama_ps": ("ollama", ["ps"], False),
    "ollama_version": ("ollama", ["--version"], False),
    "disk_usage": ("df", ["-h", "/"], False),
    "uptime": ("uptime", [], False),
    "macos_version": ("sw_vers", [], False),
    "python_version": ("python3", ["--version"], False),
    "list_workspace": ("ls", ["-la"], False),
}


def terminal_allowed_commands() -> list[dict[str, str]]:
    return [
        {"name": key, "command": f"{binary} {' '.join(args)}".strip()}
        for key, (binary, args, _extra) in sorted(ALLOWLIST.items())
    ]


def terminal_run(command_name: str, timeout_seconds: int = 15) -> dict[str, Any]:
    if command_name not in ALLOWLIST:
        raise ValueError(f"Command '{command_name}' is not allowlisted. Permitted: {sorted(ALLOWLIST)}")
    binary, fixed_args, _ = ALLOWLIST[command_name]
    resolved = find_binary(binary)
    if not resolved:
        return {"ok": False, "command_name": command_name, "error": f"Binary '{binary}' not found."}
    timeout = max(1, min(int(timeout_seconds), 30))
    proc = subprocess.run(
        git_command(project_root(), *fixed_args) if binary == "git" else [resolved, *fixed_args],
        cwd=str(project_root()),
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
        check=False,
    )
    return {
        "ok": proc.returncode == 0,
        "command_name": command_name,
        "returncode": proc.returncode,
        "stdout": proc.stdout[:10_000],
        "stderr": proc.stderr[:4_000],
    }


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("terminal_mcp", log_level="WARNING")

    @mcp.tool()
    def list_allowed_commands() -> list[dict[str, str]]:
        """List all allowlisted local terminal commands available through terminal_mcp."""
        return terminal_allowed_commands()

    @mcp.tool()
    def run_allowed_command(command_name: str, timeout_seconds: int = 15) -> dict[str, Any]:
        """Run one strictly allowlisted diagnostic command (e.g. git_status, ollama_list, ollama_ps, disk_usage, uptime)."""
        return terminal_run(command_name=command_name, timeout_seconds=timeout_seconds)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
