"""Native MCP Server 3/5: python_mcp — Controlled isolated Python experiment runner."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp_hub.servers.common import project_root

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
    """Execute audited Python code inside an isolated temp sandbox subprocess."""
    violations = audit_python_code(code)
    if violations:
        return {
            "ok": False,
            "blocked": True,
            "issues": violations,
            "stdout": "",
            "stderr": "",
        }

    timeout = max(1, min(int(timeout_seconds), 30))
    sandbox_root = project_root() / "experiments" / "sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)

    # Minimal clean environment (no user secrets/tokens forwarded)
    clean_env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="run-") as workdir:
        script = Path(workdir) / "experiment.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=workdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
                check=False,
            )
            return {
                "ok": proc.returncode == 0,
                "blocked": False,
                "returncode": proc.returncode,
                "duration_seconds": round(time.perf_counter() - t0, 3),
                "stdout": proc.stdout[:12_000],
                "stderr": proc.stderr[:4_000],
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "blocked": False,
                "returncode": -1,
                "duration_seconds": round(time.perf_counter() - t0, 3),
                "stdout": "",
                "stderr": f"Experiment timed out after {timeout}s.",
            }


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("python_mcp")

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
