"""Native MCP Server 7: scheduler_mcp — Manage macOS launchd tasks, workflows, and file events."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from automation.events import FileEventWatcher
from automation.scheduler import TaskScheduler
from automation.workflows import execute_workflow, list_workflows


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("scheduler_mcp", log_level="WARNING")

    @mcp.tool()
    def list_available_workflows() -> list[dict[str, str]]:
        """List all runnable local automation workflows."""
        return list_workflows()

    @mcp.tool()
    def list_scheduled_jobs() -> list[dict[str, Any]]:
        """List all configured scheduled jobs and their macOS launchd labels."""
        return TaskScheduler().list_jobs()

    @mcp.tool()
    def create_scheduled_job(
        job_id: str,
        workflow: str,
        trigger_type: str,
        trigger_config: dict[str, Any],
        params: dict[str, Any] | None = None,
        skip_under_memory_pressure: bool = False,
        description: str = "",
    ) -> dict[str, Any]:
        """Register or update a scheduled job (trigger_type: calendar|interval|watch_path) and stage its launchd plist."""
        sched = TaskScheduler()
        job = sched.upsert_job(
            job_id=job_id,
            workflow=workflow,
            trigger_type=trigger_type,
            trigger_config=trigger_config,
            params=params or {},
            skip_under_memory_pressure=skip_under_memory_pressure,
            description=description,
        )
        plists = sched.render_plists(job_id=job["job_id"])
        return {"job": job, "rendered_plist": plists[0] if plists else None}

    @mcp.tool()
    def run_workflow_now(workflow: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one of the registered local workflows immediately."""
        return execute_workflow(workflow, params or {}).to_dict()

    @mcp.tool()
    def get_job_history(job_id: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """Return recent scheduled job run logs and durations."""
        return TaskScheduler().recent_runs(job_id=job_id, limit=limit)

    @mcp.tool()
    def scan_knowledge_changes() -> list[dict[str, Any]]:
        """Detect created, modified, or deleted files in knowledge/ since the last scan."""
        return [e.to_dict() for e in FileEventWatcher().scan_changes(persist=False)]

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
