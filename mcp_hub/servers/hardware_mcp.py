"""MCP server: hardware_mcp. Memory, disk, load and loaded models on this Mac."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.model_manager import ModelManager
from core.telemetry import capture_hardware_snapshot


def get_hardware_status() -> dict[str, Any]:
    load = os.getloadavg()
    return {
        **capture_hardware_snapshot().to_dict(),
        "cpu_cores": os.cpu_count(),
        "load_average": {"1_min": round(load[0], 2), "5_min": round(load[1], 2), "15_min": round(load[2], 2)},
    }


def list_top_memory_processes(limit: int = 10) -> list[dict[str, Any]]:
    proc = subprocess.run(["/bin/ps", "-axo", "pid=,rss=,comm="], capture_output=True, text=True, timeout=10, check=True)
    rows = (line.split(None, 2) for line in proc.stdout.splitlines())
    processes: list[dict[str, Any]] = [
        {"pid": int(row[0]), "name": Path(row[2]).name, "memory_mb": round(int(row[1]) / 1024, 1)}
        for row in rows if len(row) == 3
    ]
    return sorted(processes, key=lambda p: p["memory_mb"], reverse=True)[: max(1, min(int(limit), 30))]


def list_loaded_models() -> list[dict[str, Any]]:
    return [model.to_dict() for model in ModelManager().running_models()]


def unload_model(name: str) -> dict[str, Any]:
    manager = ModelManager()
    loaded = [model.name for model in manager.running_models()]
    if name not in loaded:
        raise ValueError(f"'{name}' is not loaded. Loaded: {loaded}")
    manager.unload(name)
    return {"unloaded": name}


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("hardware_mcp", log_level="WARNING")

    @mcp.tool(name="get_hardware_status")
    def status() -> dict[str, Any]:
        """Chip, total and available unified memory, free disk space and CPU load."""
        return get_hardware_status()

    @mcp.tool(name="list_top_memory_processes")
    def top(limit: int = 10) -> list[dict[str, Any]]:
        """The programs using the most memory right now."""
        return list_top_memory_processes(limit)

    @mcp.tool(name="list_loaded_models")
    def loaded() -> list[dict[str, Any]]:
        """AI models currently held in memory by Ollama."""
        return list_loaded_models()

    @mcp.tool(name="unload_model")
    def unload(name: str) -> dict[str, Any]:
        """Free the memory used by a loaded model."""
        return unload_model(name)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
