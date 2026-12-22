"""Everyday questions, writing and sums. Also takes tasks no specialist fits."""
from agents.base import AgentProfile

PROFILE = AgentProfile(
    name="general",
    description="Everyday questions, explanations, writing text (also to a file), sums, dates, and your saved notes or preferences.",
    instructions="You are a careful general assistant. Look in the person's own notes and memory when the question is about them.",
    servers=("filesystem_mcp", "memory_mcp"),
    tools=frozenset({
        "safe_math", "current_time", "list_directory", "read_file", "write_file",
        "rag_search", "recall_personal_memory", "save_fact", "save_decision",
    }),
)
