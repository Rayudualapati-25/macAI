"""Runs a suite of fixed tasks against one model and scores the answers.

Three kinds of case: `chat` (one answer), `tool` (the agent loop with real or stand-in tools) and
`delegate` (does the orchestrator pick the right agents?).
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents import AGENTS
from agents.base import SHARED_RULES
from core.executor import ExecutionEngine, ToolDefinition, ToolDispatcher, create_builtin_dispatcher
from core.model_manager import OllamaUnavailableError
from core.model_router import Completer, RoutedResponse, TaskRequest
from core.orchestrator import Delegator
from core.planner import PlanStep
from evaluations.checks import CHECKS, check_output
from evaluations.stats import wilson_interval
from evaluations.store import EvaluationStore

DEFAULT_SUITE = Path(__file__).resolve().parent / "suites" / "core.json"
MAX_TRIALS = 20
SAVED_OUTPUT_CHARS = 2000
SYSTEM_PROMPT = f"You are a careful assistant.\n\n{SHARED_RULES}"  # the rules every agent works under

Progress = Callable[[int, int, dict[str, Any]], None]


def _case_problem(case: Any) -> str:
    if not isinstance(case, dict) or not case.get("id") or not case.get("prompt"):
        return "every case needs an 'id' and a 'prompt'"
    if case.get("kind") not in _KINDS:
        return f"case '{case['id']}' has an unknown kind"
    if case["kind"] == "delegate":
        return "" if case.get("agents") and set(case["agents"]) <= AGENTS.keys() else f"case '{case['id']}' needs known 'agents'"
    checks = case.get("expect")
    if not checks or any(check.get("type") not in CHECKS for check in checks):
        return f"case '{case['id']}' needs at least one known check in 'expect'"
    return ""


def load_suite(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_SUITE
    raw = path.read_bytes()
    suite = json.loads(raw)
    cases = suite.get("cases") if isinstance(suite, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path.name} has no cases.")
    problem = next(filter(None, map(_case_problem, cases)), "")
    if problem:
        raise ValueError(f"{path.name}: {problem}.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError(f"{path.name}: case ids must be unique.")
    return {"name": suite.get("name", path.stem), "version": hashlib.sha256(raw).hexdigest()[:12], "cases": cases}


class _MeasuredRouter:
    """Sends every request with the settings under test and records how long it took."""

    def __init__(self, router: Completer, model: str | None, think: bool | None):
        self._router = router
        self._model = model
        self._think = think
        self.responses: list[RoutedResponse] = []
        self.offline: OllamaUnavailableError | None = None

    def complete(self, request: TaskRequest) -> RoutedResponse:
        # Planning always runs without thinking, so the setting under test must not change that.
        think = self._think if request.require_thinking is None else request.require_thinking
        tested = replace(request, explicit_model=self._model, force_tier="main", require_thinking=think)
        try:
            response = self._router.complete(tested)
        except OllamaUnavailableError as error:
            self.offline = error  # the agent loop turns errors into failed steps, so remember this one
            raise
        self.responses = [*self.responses, response]
        return response


def _run_checks(case: dict[str, Any], output: str) -> tuple[bool, str]:
    failures = [detail for ok, detail in (check_output(e, output) for e in case["expect"]) if not ok]
    return not failures, "; ".join(failures)


def _chat(case: dict[str, Any], router: Any) -> tuple[bool, str, str]:
    request = TaskRequest(prompt=case["prompt"], system_prompt=SYSTEM_PROMPT, task_type="reasoning")
    output = router.complete(request).result.content
    return *_run_checks(case, output), output


def _always(answer: Any) -> Callable[[dict[str, Any]], Any]:
    return lambda _arguments: answer


def _tools_for(case: dict[str, Any]) -> ToolDispatcher:
    dispatcher = create_builtin_dispatcher()
    for name, spec in case.get("tools", {}).items():
        dispatcher.register(
            ToolDefinition(
                name=name, description=spec["description"], parameters={"type": "object", "properties": {}},
                handler=_always(spec["returns"]),
            )
        )
    return dispatcher


def _tool(case: dict[str, Any], router: Any) -> tuple[bool, str, str]:
    step = PlanStep(id=case["id"], title=case["id"], instruction=case["prompt"], expected_output="A short answer.")
    engine = ExecutionEngine(router, dispatcher=_tools_for(case), system_prompt=SYSTEM_PROMPT)
    result = engine.execute_step(step, goal=case["prompt"])
    if result.status != "completed":
        return False, result.error, result.output
    called = {trace.tool_name for trace in result.tool_traces}
    skipped = sorted(set(case.get("must_call", [])) - called)
    forbidden = sorted(set(case.get("must_not_call", [])) & called)
    passed, detail = _run_checks(case, result.output)
    notes = [f"did not call {skipped}" if skipped else "", f"called {forbidden}" if forbidden else "", detail]
    return passed and not skipped and not forbidden, "; ".join(filter(None, notes)), result.output


def _delegate(case: dict[str, Any], router: Any) -> tuple[bool, str, str]:
    """Right specialists, whatever the number of tasks they get."""
    chosen = [step.agent for step in Delegator(router, AGENTS).create_plan(case["prompt"]).steps]
    ok = set(chosen) == set(case["agents"])
    return ok, "" if ok else f"expected {case['agents']}", f"chose {chosen}"


_KINDS: dict[str, Callable[[dict[str, Any], Any], tuple[bool, str, str]]] = {
    "chat": _chat,
    "tool": _tool,
    "delegate": _delegate,
}


def _run_case(case: dict[str, Any], trial: int, router: _MeasuredRouter) -> dict[str, Any]:
    before = len(router.responses)
    try:
        passed, detail, output = _KINDS[case["kind"]](case, router)
    except (RuntimeError, ValueError, OSError) as exc:
        passed, detail, output = False, f"error: {exc}", ""
    calls = [response.result for response in router.responses[before:]]
    speeds = [call.decode_tokens_per_sec for call in calls if call.decode_tokens_per_sec]
    return {
        "case_id": case["id"],
        "trial": trial,
        "passed": passed,
        "detail": detail[:500],
        "output": output[:SAVED_OUTPUT_CHARS],
        "seconds": round(sum(call.wall_seconds for call in calls), 2),
        "tokens_per_second": round(statistics.fmean(speeds), 1) if speeds else None,
    }


def _summarize(
    suite: dict[str, Any], results: list[dict[str, Any]], *, model: str, think: bool | None, trials: int,
    started: datetime, seconds: float,
) -> dict[str, Any]:
    passed, total, cases = sum(r["passed"] for r in results), len(results), len(suite["cases"])
    # Repeats of one case are not independent, so only the number of cases narrows the range.
    low, high = wilson_interval(cases * passed / total, cases)
    speeds = [r["tokens_per_second"] for r in results if r["tokens_per_second"]]
    return {
        "id": started.strftime("eval-%Y%m%dT%H%M%S%fZ"),
        "suite": suite["name"],
        "suite_version": suite["version"],
        "model": model,
        "think": think,
        "trials": trials,
        "started_at": started.isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "passed": passed,
        "total": total,
        "rate": round(passed / total, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "median_seconds": round(statistics.median(r["seconds"] for r in results), 2),
        "tokens_per_second": round(statistics.fmean(speeds), 1) if speeds else None,
    }


def run_suite(
    router: Completer,
    suite: dict[str, Any] | None = None,
    *,
    model: str | None = None,
    think: bool | None = None,
    trials: int = 1,
    store: EvaluationStore | None = None,
    on_progress: Progress = lambda done, total, result: None,
    should_stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """Run every case `trials` times and save the outcome. A stopped run is not saved."""
    if not 1 <= trials <= MAX_TRIALS:
        raise ValueError(f"Trials must be from 1 to {MAX_TRIALS}.")
    suite = suite or load_suite()
    measured = _MeasuredRouter(router, model, think)
    work = [(case, trial) for trial in range(1, trials + 1) for case in suite["cases"]]
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    results: list[dict[str, Any]] = []
    for case, trial in work:
        if should_stop():
            raise InterruptedError("The evaluation was stopped, so nothing was saved.")
        results = [*results, _run_case(case, trial, measured)]
        if measured.offline:
            raise measured.offline  # a missing server says nothing about the model, so nothing is saved
        on_progress(len(results), len(work), results[-1])
    if not measured.responses:
        raise RuntimeError(f"No case got an answer from the model. First error: {results[0]['detail']}")
    summary = _summarize(
        suite, results, model=measured.responses[-1].result.model, think=think, trials=trials,
        started=started, seconds=time.perf_counter() - clock,
    )
    (store or EvaluationStore()).save(summary, results)
    return summary
