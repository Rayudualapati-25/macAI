"""MCP server: experiment_mcp. Runs and compares evaluations of local models."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.model_router import ModelRouter
from evaluations.runner import run_suite
from evaluations.store import EvaluationStore, compare_runs


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("experiment_mcp", log_level="WARNING")

    @mcp.tool()
    def list_evaluations(limit: int = 10) -> list[dict[str, Any]]:
        """Recent evaluation runs: model, pass rate with its 95% range, and speed."""
        return EvaluationStore().recent(limit)

    @mcp.tool()
    def get_evaluation(evaluation_id: str) -> dict[str, Any]:
        """One evaluation run with the result of every case."""
        return EvaluationStore().get(evaluation_id)

    @mcp.tool()
    def compare_evaluations(before_id: str, after_id: str) -> dict[str, Any]:
        """List which cases got better or worse between two evaluation runs."""
        store = EvaluationStore()
        return compare_runs(store.get(before_id), store.get(after_id))

    @mcp.tool()
    def run_evaluation(model: str = "", trials: int = 1) -> dict[str, Any]:
        """Score a local model on the core suite. Takes several minutes. Empty model means the main model."""
        return run_suite(ModelRouter(), model=model or None, trials=trials)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
