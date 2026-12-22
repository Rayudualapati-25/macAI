"""Native MCP Server 3/5: python_mcp — Controlled isolated Python experiment runner."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp_hub.servers.common import project_root
from security.sandbox import run_python

BLOCKED_IMPORTS = {
    "subprocess",
    "shutil",
    "socket",
    "http",
    "urllib",
    "ctypes",
    "multiprocessing",
    "pty",
    "fcntl",
    "signal",
    "webbrowser",
    "ftplib",
    "smtplib",
    "telnetlib",
    "ssl",
}

BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input"}
BLOCKED_OS_ATTRS = {"system", "popen", "remove", "unlink", "rmdir", "rename", "kill", "execv", "fork", "spawnv"}
MAX_CODE_CHARS = 24_000


def audit_python_code(code: str) -> list[str]:
    """Static AST audit blocking network, process spawning, dynamic eval, and destructive OS calls."""
    if not code or not code.strip():
        return ["Code snippet is empty."]
    if len(code) > MAX_CODE_CHARS:
        return [f"Code exceeds {MAX_CODE_CHARS} character safety cap."]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in BLOCKED_IMPORTS or top == "os":
                    violations.append(f"Blocked import: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in BLOCKED_IMPORTS or top == "os":
                violations.append(f"Blocked from-import: '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                violations.append(f"Blocked builtin call: '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in BLOCKED_OS_ATTRS:
                violations.append(f"Blocked method call: '.{node.func.attr}()'")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr in {"__subclasses__", "__globals__", "__builtins__", "__import__", "__class__"}:
                violations.append(f"Blocked dunder attribute access: '{node.attr}'")
    return violations


def python_check_syntax(code: str) -> dict[str, Any]:
    violations = audit_python_code(code)
    return {"safe_and_valid": len(violations) == 0, "issues": violations}


def python_run_experiment(code: str, timeout_seconds: int = 10) -> dict[str, Any]:
    """Run Python in the macOS sandbox. The audit first gives a clear message for the obvious cases."""
    violations = audit_python_code(code)
    if violations:
        return {
            "ok": False,
            "blocked": True,
            "issues": violations,
            "stdout": "",
            "stderr": "",
        }

    result = run_python(
        code,
        work_root=project_root() / "experiments" / "sandbox",
        timeout_seconds=max(1, min(int(timeout_seconds), 30)),
    )
    return {
        "ok": result.ok,
        "blocked": False,
        "returncode": result.returncode,
        "duration_seconds": result.seconds,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("python_mcp", log_level="WARNING")

    @mcp.tool()
    def check_python_code(code: str) -> dict[str, Any]:
        """Audit a Python snippet for syntax errors and sandbox policy compliance before execution."""
        return python_check_syntax(code=code)

    @mcp.tool()
    def run_python_experiment(code: str, timeout_seconds: int = 10) -> dict[str, Any]:
        """Run a controlled, AST-audited Python calculation or data experiment in an isolated subprocess."""
        return python_run_experiment(code=code, timeout_seconds=timeout_seconds)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
