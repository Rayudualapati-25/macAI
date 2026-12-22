"""Checks another agent's result. It can only read, so a review never changes anything."""
from agents.base import AgentProfile

PROFILE = AgentProfile(
    name="reviewer",
    description="Checking another task's result for mistakes: facts, references, sums, code. Use after the task it checks.",
    instructions=(
        "You check someone else's work. Test each important claim yourself with a tool instead of trusting the text. "
        "List what is wrong or unproven, most serious first, with the evidence. If it holds up, say so in one line."
    ),
    servers=("filesystem_mcp", "python_mcp", "research_mcp", "memory_mcp"),
    tools=frozenset({
        "safe_math", "list_directory", "read_file", "search_files", "check_python_code", "run_python_experiment",
        "search_arxiv", "lookup_doi", "rag_search",
    }),
)
