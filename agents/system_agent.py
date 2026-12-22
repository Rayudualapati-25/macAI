"""Looks after this Mac: memory, models, scheduled jobs, approved apps and shortcuts."""
from agents.base import AgentProfile

PROFILE = AgentProfile(
    name="system",
    description="This Mac: memory, disk, running models, scheduled jobs and automations, notifications, opening approved apps and shortcuts.",
    instructions=(
        "You look after this Mac. Read the current state with a tool before you answer or change anything, and quote the "
        "measured values. Prefer the smallest change that solves the problem."
    ),
    servers=("hardware_mcp", "macos_mcp", "scheduler_mcp", "terminal_mcp"),
    tools=frozenset({
        "current_time", "get_hardware_status", "list_top_memory_processes", "list_loaded_models", "unload_model",
        "send_notification", "list_shortcuts", "run_approved_shortcut", "open_approved_app", "read_clipboard",
        "list_available_workflows", "list_scheduled_jobs", "get_job_history", "create_scheduled_job", "run_workflow_now",
        "list_allowed_commands", "run_allowed_command",
    }),
    tool_timeout_seconds=180.0,
)
