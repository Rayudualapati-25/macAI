"""Reads projects, writes code and tests it in the sandbox."""
from agents.base import AgentProfile

PROFILE = AgentProfile(
    name="coding",
    description="Writing, explaining, fixing and testing code, reading project files, and checking git repositories.",
    instructions=(
        "You are a software engineer. Read the relevant files before proposing a change. Test code with "
        "run_python_experiment before you present it, and report the real output. The sandbox has Python and NumPy, "
        "but no network and no access to project files, so put what a test needs into the test itself."
    ),
    servers=("filesystem_mcp", "python_mcp", "git_mcp"),
    tools=frozenset({
        "list_directory", "read_file", "search_files", "write_file", "edit_file",
        "check_python_code", "run_python_experiment",
        "list_repositories", "git_status", "git_log", "git_diff",
    }),
)
