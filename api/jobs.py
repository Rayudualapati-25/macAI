"""What the dashboard can start. Each job returns a status and a text to show."""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from agents.literature import write_literature_report
from api.runs import Job, RunContext
from automation.workflows import execute_workflow
from core.model_router import ModelRouter
from core.orchestrator import Orchestrator, StoppableRouter
from core.telemetry import project_root
from evaluations.runner import run_suite
from memory import MemoryEngine

APPROVAL_WAIT_SECONDS = 600


def _read(rel_path: str) -> str:
    return (project_root() / rel_path).read_text(encoding="utf-8")


def _goal(context: RunContext) -> dict[str, Any]:
    router = ModelRouter()
    team = Orchestrator(
        router,
        memory=MemoryEngine(router=router),
        approval_wait_seconds=APPROVAL_WAIT_SECONDS,
        should_stop=context.should_stop,
        on_event=context.on_event,
    )
    report = team.run(
        context.params["goal"], agent=context.params["agent"], review=context.params["review"], run_id=context.run_id
    )
    return {"status": report.status, "text": report.final_answer}


def _literature(context: RunContext) -> dict[str, Any]:
    router = StoppableRouter(ModelRouter(), context.should_stop)
    report = write_literature_report(
        context.params["topic"], router=router, max_papers=context.params["papers"], sort_by=context.params["sort"]
    )
    return {
        "status": "completed" if report.ok else "partial",
        "text": _read(report.rel_path),
        "files": [report.rel_path, report.bib_path],
    }


def _evaluation(context: RunContext) -> dict[str, Any]:
    summary = run_suite(
        ModelRouter(),
        model=context.params["model"],
        trials=context.params["trials"],
        think=context.params["think"],
        should_stop=context.should_stop,
        on_progress=lambda done, total, result: context.on_event(
            "case", {"done": done, "total": total, "id": result["case_id"], "passed": result["passed"]}
        ),
    )
    text = f"{summary['model']} passed {summary['passed']} of {summary['total']} cases."
    return {"status": "completed", "text": text, "evaluation_id": summary["id"]}


def _brief(_context: RunContext) -> dict[str, Any]:
    outcome = execute_workflow("daily_brief")
    return {"status": "completed" if outcome.ok else "partial", "text": _read(outcome.data["rel_path"])}


JOBS: Mapping[str, Job] = MappingProxyType(
    {"goal": _goal, "literature": _literature, "evaluation": _evaluation, "brief": _brief}
)
