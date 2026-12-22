"""The API's addresses. Every answer uses the shape from api/envelope.py."""
from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool

from agents import AGENTS
from api.envelope import success
from api.runs import RunManager
from automation.daily_brief.deadlines import add_deadline, remove_deadline, upcoming_deadlines
from automation.scheduler import TaskScheduler
from core.model_manager import ModelManager
from core.model_router import ModelRouter, TaskRequest
from core.telemetry import MetricsStore, capture_hardware_snapshot, project_root
from evaluations.store import EvaluationStore, compare_runs
from security.approvals import ApprovalStore
from security.permissions import ASK, load_tool_levels

DEADLINE_WINDOW_DAYS = 365
BRIEF_PREFIX = "daily-brief-"

Answer = dict[str, Any]


def _known_agent(name: str) -> str:
    if name not in AGENTS:
        raise ValueError(f"unknown agent, choose from {', '.join(AGENTS)}")
    return name


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GoalRequest(_Request):
    kind: Literal["goal"]
    goal: str = Field(min_length=1, max_length=4000)
    agent: Annotated[str, AfterValidator(_known_agent)] | None = None
    review: StrictBool = True

    @property
    def title(self) -> str:
        return " ".join(self.goal.split())[:140]


class LiteratureRequest(_Request):
    kind: Literal["literature"]
    topic: str = Field(min_length=1, max_length=200)
    papers: int = Field(default=8, ge=1, le=15)
    sort: Literal["relevance", "recent"] = "relevance"

    @property
    def title(self) -> str:
        return f"Literature report: {self.topic}"


class EvaluationRequest(_Request):
    kind: Literal["evaluation"]
    model: str | None = Field(default=None, min_length=1, max_length=120)
    trials: int = Field(default=1, ge=1, le=10)
    think: StrictBool | None = None

    @property
    def title(self) -> str:
        return f"Evaluation: {self.model or 'main model'}"


class BriefRequest(_Request):
    kind: Literal["brief"]

    @property
    def title(self) -> str:
        return "Daily brief"


RunRequest = Annotated[
    GoalRequest | LiteratureRequest | EvaluationRequest | BriefRequest, Body(discriminator="kind")
]


class ApprovalAnswer(_Request):
    approved: StrictBool


class DeadlineRequest(_Request):
    title: str = Field(min_length=1, max_length=200)
    due: str = Field(max_length=10)


def run_routes(manager: RunManager) -> APIRouter:
    router = APIRouter(prefix="/api/runs")

    @router.get("")
    def list_runs() -> Answer:
        return success(manager.store.recent())

    @router.post("")
    def start_run(request: RunRequest) -> Answer:
        return success(manager.submit(request.kind, request.title, request.model_dump(exclude={"kind"})))

    @router.get("/{run_id}")
    def show_run(run_id: str) -> Answer:
        return success(manager.get(run_id))

    @router.post("/{run_id}/stop")
    def stop_run(run_id: str) -> Answer:
        return success(manager.stop(run_id))

    return router


data_routes = APIRouter(prefix="/api")


@data_routes.get("/agents")
def list_agents() -> Answer:
    levels = load_tool_levels()
    return success(
        [
            {
                "name": agent.name,
                "description": agent.description,
                "tools": [{"name": tool, "asks_first": levels.get(tool) == ASK} for tool in sorted(agent.tools)],
            }
            for agent in AGENTS.values()
        ]
    )


@data_routes.get("/approvals")
def list_approvals() -> Answer:
    return success([request.to_dict() for request in ApprovalStore().pending()])


@data_routes.post("/approvals/{request_id}")
def answer_approval(request_id: int, answer: ApprovalAnswer) -> Answer:
    return success(ApprovalStore().decide(request_id, approved=answer.approved).to_dict())


@data_routes.get("/audit")
def list_tool_use() -> Answer:
    return success(ApprovalStore().audit_log(limit=100))


@data_routes.get("/brief")
def show_brief() -> Answer:
    notes = sorted((project_root() / "knowledge" / "notes").glob(f"{BRIEF_PREFIX}????-??-??.md"))
    if not notes:
        return success(None)
    return success({"date": notes[-1].stem.removeprefix(BRIEF_PREFIX), "text": notes[-1].read_text(encoding="utf-8")})


@data_routes.get("/deadlines")
def list_deadlines() -> Answer:
    today = date.today()
    return success(
        [
            {"title": d.title, "due": d.due.isoformat(), "days_left": d.days_left(today)}
            for d in upcoming_deadlines(today, DEADLINE_WINDOW_DAYS)
        ]
    )


@data_routes.post("/deadlines")
def create_deadline(request: DeadlineRequest) -> Answer:
    added = add_deadline(request.title, request.due)
    return success({"title": added.title, "due": added.due.isoformat()})


@data_routes.post("/deadlines/remove")
def delete_deadline(request: DeadlineRequest) -> Answer:
    removed = remove_deadline(request.title, request.due)
    return success({"title": removed.title, "due": removed.due.isoformat()})


@data_routes.get("/evaluations")
def list_evaluations() -> Answer:
    return success(EvaluationStore().recent())


@data_routes.get("/evaluations/{evaluation_id}")
def show_evaluation(evaluation_id: str) -> Answer:
    return success(EvaluationStore().get(evaluation_id))


@data_routes.get("/evaluations/compare/{before_id}/{after_id}")
def compare_evaluations(before_id: str, after_id: str) -> Answer:
    store = EvaluationStore()
    return success(compare_runs(store.get(before_id), store.get(after_id)))


def _model_roles(manager: ModelManager, installed: list[str] | None) -> list[Answer]:
    """Which model does which kind of work, and which one was configured for it."""
    router = ModelRouter(manager=manager)
    decisions = [
        router.route(TaskRequest(prompt="", force_tier=tier), installed_models=installed, loaded_models=[])
        for tier in ("main", "fast", "embed")
    ]
    return [{"role": d.tier, "wanted": d.configured_model, "used": d.selected_model} for d in decisions]


@data_routes.get("/system")
def show_system() -> Answer:
    manager = ModelManager()
    online = manager.health()
    installed = manager.list_models() if online else []
    return success(
        {
            "roles": _model_roles(manager, [m.name for m in installed] if online else None),
            "hardware": capture_hardware_snapshot().to_dict(),
            "ollama_online": online,
            "installed_models": [m.to_dict() for m in installed],
            "loaded_models": [m.to_dict() for m in manager.running_models()] if online else [],
            "model_use": MetricsStore().summary_by_model(),
        }
    )


@data_routes.get("/jobs")
def list_jobs() -> Answer:
    scheduler = TaskScheduler()
    installed = {path.stem for path in scheduler.launch_agents_dir.glob("com.personalai.*.plist")}
    jobs = [{**job, "installed": job["launchd_label"] in installed} for job in scheduler.list_jobs()]
    return success({"jobs": jobs, "recent": scheduler.recent_runs(limit=10)})
