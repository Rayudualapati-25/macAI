"""Native MCP Server 5/5: macos_mcp — Safe native macOS telemetry, notifications, Shortcuts & approved apps."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.telemetry import capture_hardware_snapshot
from mcp_hub.servers.common import find_binary, project_root


NOTIFY_SCRIPT = "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run"


def load_macos_allowlist() -> dict[str, list[str]]:
    cfg_path = project_root() / "config" / "approved_macos.json"
    if not cfg_path.is_file():
        return {"approved_apps": [], "approved_shortcuts": []}
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "approved_apps": list(data.get("approved_apps", [])),
        "approved_shortcuts": list(data.get("approved_shortcuts", [])),
    }


def macos_system_status() -> dict[str, Any]:
    hw = capture_hardware_snapshot().to_dict()
    power = ""
    pmset = find_binary("pmset")
    if pmset:
        proc = subprocess.run([pmset, "-g", "batt"], capture_output=True, text=True, timeout=5, check=False)
        power = " ".join(proc.stdout.strip().splitlines())[:300]
    binaries = {
        name: find_binary(name)
        for name in ("ollama", "pdftotext", "tectonic", "obsidian-cli", "shortcuts", "osascript", "git", "mlx.launch")
    }
    return {
        "hardware": hw,
        "power": power,
        "binaries": binaries,
        "allowlist": load_macos_allowlist(),
    }


def macos_notify(title: str, message: str) -> dict[str, Any]:
    osascript = find_binary("osascript")
    if not osascript:
        return {"ok": False, "error": "osascript binary not found."}
    proc = subprocess.run(
        # Without "--", a title of "-e" would make osascript run the message as a script.
        [osascript, "-e", NOTIFY_SCRIPT, "--", title[:120], message[:240]],
        capture_output=True,
        text=True,
        timeout=10,
        shell=False,
        check=False,
    )
    return {"ok": proc.returncode == 0, "stderr": proc.stderr.strip()}


def macos_list_shortcuts() -> dict[str, Any]:
    shortcuts_bin = find_binary("shortcuts")
    if not shortcuts_bin:
        return {"ok": False, "shortcuts": [], "error": "shortcuts CLI not found."}
    proc = subprocess.run([shortcuts_bin, "list"], capture_output=True, text=True, timeout=10, shell=False, check=False)
    names = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    approved = set(load_macos_allowlist()["approved_shortcuts"])
    return {
        "ok": proc.returncode == 0,
        "shortcuts": names[:200],
        "approved_shortcuts": sorted(approved),
    }


def macos_run_shortcut(name: str, input_text: str = "") -> dict[str, Any]:
    approved = load_macos_allowlist()["approved_shortcuts"]
    if name not in approved:
        raise ValueError(
            f"Shortcut '{name}' is not approved in config/approved_macos.json. Approved: {approved}"
        )
    shortcuts_bin = find_binary("shortcuts")
    if not shortcuts_bin:
        return {"ok": False, "error": "shortcuts CLI not found."}
    proc = subprocess.run(
        [shortcuts_bin, "run", name],
        input=input_text or None,
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
        check=False,
    )
    return {
        "ok": proc.returncode == 0,
        "shortcut": name,
        "stdout": proc.stdout[:4000],
        "stderr": proc.stderr[:1000],
    }


def macos_open_app(app_name: str) -> dict[str, Any]:
    approved = load_macos_allowlist()["approved_apps"]
    if app_name not in approved:
        raise ValueError(
            f"App '{app_name}' is not approved in config/approved_macos.json. Approved: {approved}"
        )
    open_bin = find_binary("open")
    if not open_bin:
        return {"ok": False, "error": "macOS `open` command not found."}
    proc = subprocess.run([open_bin, "-a", app_name], capture_output=True, text=True, timeout=10, shell=False, check=False)
    return {"ok": proc.returncode == 0, "app": app_name, "stderr": proc.stderr.strip()}


def macos_clipboard_read(max_chars: int = 8000) -> dict[str, Any]:
    pbpaste = find_binary("pbpaste")
    if not pbpaste:
        return {"ok": False, "text": "", "error": "pbpaste not found."}
    proc = subprocess.run([pbpaste], capture_output=True, text=True, timeout=5, shell=False, check=False)
    text = proc.stdout
    return {"ok": proc.returncode == 0, "truncated": len(text) > max_chars, "text": text[:max_chars]}


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("macos_mcp", log_level="WARNING")

    @mcp.tool()
    def get_system_status() -> dict[str, Any]:
        """Inspect Apple M3 Max unified memory, disk headroom, battery/power, and local binaries."""
        return macos_system_status()

    @mcp.tool()
    def send_notification(title: str, message: str) -> dict[str, Any]:
        """Display a native macOS Notification Center banner."""
        return macos_notify(title=title, message=message)

    @mcp.tool()
    def list_shortcuts() -> dict[str, Any]:
        """List installed Apple Shortcuts and highlight which ones are approved to run."""
        return macos_list_shortcuts()

    @mcp.tool()
    def run_approved_shortcut(name: str, input_text: str = "") -> dict[str, Any]:
        """Execute an explicitly approved Apple Shortcut listed in config/approved_macos.json."""
        return macos_run_shortcut(name=name, input_text=input_text)

    @mcp.tool()
    def open_approved_app(app_name: str) -> dict[str, Any]:
        """Open an explicitly approved macOS application listed in config/approved_macos.json."""
        return macos_open_app(app_name=app_name)

    @mcp.tool()
    def read_clipboard(max_chars: int = 8000) -> dict[str, Any]:
        """Read current plain-text macOS clipboard contents (read-only)."""
        return macos_clipboard_read(max_chars=max_chars)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
