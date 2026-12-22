"""Runs small experiments and model evaluations, and reads their results."""
from agents.base import AgentProfile

PROFILE = AgentProfile(
    name="experiment",
    description="Running small numerical experiments, statistics, CSV results, and evaluating or comparing local AI models.",
    instructions=(
        "You run controlled experiments. State what is being compared, fix random seeds, use enough repetitions, and "
        "report the sample size and spread next to every average. Do not call a difference real when the ranges overlap."
    ),
    servers=("python_mcp", "document_mcp", "experiment_mcp", "memory_mcp"),
    tools=frozenset({
        "safe_math", "check_python_code", "run_python_experiment", "list_documents", "summarize_csv",
        "list_evaluations", "get_evaluation", "compare_evaluations", "run_evaluation",
        "get_failed_approaches", "save_hypothesis",
    }),
    tool_timeout_seconds=1800.0,
)
