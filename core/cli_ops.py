"""CLI commands for the agent team, literature reports, approvals and evaluations."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import Any

from agents import AGENTS
from agents.literature import write_literature_report
from core.model_router import ModelRouter
from core.orchestrator import DEFAULT_MAX_TASKS, Orchestrator
from evaluations.runner import run_suite
from evaluations.store import EvaluationStore, compare_runs
from memory import MemoryEngine
from security.approvals import ApprovalRequest, ApprovalStore
from security.permissions import ASK, Ask, load_tool_levels


def _note(text: str) -> None:
    print(text, file=sys.stderr)


def terminal_prompt() -> Ask | None:
    """Ask in this terminal, or return None when nobody is there to answer."""
    if not sys.stdin.isatty():
        return None

    def ask(request: ApprovalRequest) -> bool:
        _note(f"\nThe {request.agent} agent wants to use {request.tool} with:\n{request.arguments_text}")
        try:
            return input("Allow this once? [y/N] ").strip().lower() in {"y", "yes"}
        except EOFError:
            return False

    return ask


def show_event(kind: str, data: dict[str, Any]) -> None:
    if kind == "planned":
        _note("\n".join(f"{step['id']}: {step['title']} ({step['agent']} agent)" for step in data["steps"]))
    elif kind == "step_started":
        _note(f"Working on {data['id']}...")
    elif kind == "tool":
        _note(f"  {data['tool']}" + ("" if data["allowed"] else f": refused. {data['reason']}"))
    elif kind == "step_finished":
        _note(f"Finished {data['id']}." if data["ok"] else f"{data['id']} failed: {data['note']}")


def _agents(_args: argparse.Namespace, _router: ModelRouter) -> int:
    levels = load_tool_levels()
    for profile in AGENTS.values():
        tools = ", ".join(f"{t} (asks first)" if levels.get(t) == ASK else t for t in sorted(profile.tools))
        print(f"{profile.name}: {profile.description}\n  Tools: {tools}\n")
    return 0


def _orchestrate(args: argparse.Namespace, router: ModelRouter) -> int:
    team = Orchestrator(
        router,
        memory=None if args.no_memory else MemoryEngine(router=router),
        ask=terminal_prompt(),
        on_event=show_event,
    )
    report = team.run(
        args.goal, agent=args.agent, max_tasks=args.max_tasks, review=not args.no_review,
        tier=args.tier, model=args.model,
    )
    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print(report.final_answer)
    _note(f"\n[{report.status} in {report.total_wall_seconds}s, details in {report.trace_path}]")
    return 0 if report.status == "completed" else 1


def _literature(args: argparse.Namespace, router: ModelRouter) -> int:
    report = write_literature_report(args.topic, router=router, max_papers=args.papers, sort_by=args.sort)
    print(f"Report: {report.rel_path}\nReferences: {report.bib_path}")
    for problem in report.problems:
        _note(f"Problem: {problem}")
    return 0 if report.ok else 1


def _approvals(args: argparse.Namespace, _router: ModelRouter) -> int:
    store = ApprovalStore()
    if args.action in ("approve", "deny"):
        if args.id is None:
            raise ValueError(f"Say which request to {args.action}, for example: approvals {args.action} 3")
        request = store.decide(args.id, approved=args.action == "approve")
        print(f"Request {request.id} ({request.tool}): {request.status}.")
    elif args.action == "log":
        for entry in reversed(store.audit_log(limit=args.limit)):
            print(f"{entry['at']}  {'allowed' if entry['allowed'] else 'REFUSED'}  {entry['agent']}: {entry['tool']}. {entry['reason']}")
    else:
        waiting = store.pending()
        print("\n\n".join(f"#{r.id}  {r.agent} wants {r.tool}:\n{r.arguments_text}" for r in waiting) or "Nothing is waiting.")
    return 0


def _describe_run(run: dict[str, Any]) -> str:
    speed = f", {run['tokens_per_second']} tokens/s" if run["tokens_per_second"] else ""
    return (
        f"{run['id']}  {run['model']}: {run['passed']} of {run['total']} passed "
        f"({run['rate']:.0%}, 95% range {run['low']:.0%} to {run['high']:.0%}), "
        f"{run['median_seconds']}s per case{speed}"
    )


def _show_case(done: int, total: int, result: dict[str, Any]) -> None:
    _note(f"[{done}/{total}] {result['case_id']}: " + ("passed" if result["passed"] else f"FAILED. {result['detail']}"))


def _eval(args: argparse.Namespace, router: ModelRouter) -> int:
    if args.action == "run":
        print(_describe_run(run_suite(router, model=args.model, think=args.think, trials=args.trials, on_progress=_show_case)))
        return 0
    store = EvaluationStore()
    if args.action == "list":
        print("\n".join(map(_describe_run, store.recent())) or "No evaluations yet. Start one with: eval run")
    elif args.action == "show":
        print(json.dumps(store.get(args.id), indent=2))
    else:
        print(json.dumps(compare_runs(store.get(args.before), store.get(args.after)), indent=2))
    return 0


def _serve(args: argparse.Namespace, _router: ModelRouter) -> int:
    # Imported here, because loading the web framework would slow down every other command.
    from api.server import serve

    return serve(args.port, open_browser=not args.no_open)


COMMANDS: dict[str, Callable[[argparse.Namespace, ModelRouter], int]] = {
    "agents": _agents,
    "orchestrate": _orchestrate,
    "literature": _literature,
    "approvals": _approvals,
    "eval": _eval,
    "serve": _serve,
}


def add_parsers(sub: Any) -> None:
    sub.add_parser("agents", help="List the agents, what they do and which tools they may use")

    team = sub.add_parser("orchestrate", help="Give a goal to the agent team, which splits it up and does it")
    team.add_argument("goal")
    team.add_argument("--agent", choices=sorted(AGENTS), help="Use this agent instead of letting the model choose")
    team.add_argument("--max-tasks", type=int, default=DEFAULT_MAX_TASKS)
    team.add_argument("--no-review", action="store_true", help="Skip the model's check of each result (faster)")
    team.add_argument("--no-memory", action="store_true", help="Do not use or update saved memory")
    team.add_argument("--tier", choices=["main", "fast"])
    team.add_argument("--model")
    team.add_argument("--json", action="store_true", dest="json_output")

    literature = sub.add_parser("literature", help="Write a cited report on a topic from arXiv abstracts")
    literature.add_argument("topic")
    literature.add_argument("--papers", type=int, default=8)
    literature.add_argument("--sort", choices=["relevance", "recent"], default="relevance")

    serve = sub.add_parser("serve", help="Open the dashboard in your browser")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--no-open", action="store_true", help="Print the link without opening it")

    approvals = sub.add_parser("approvals", help="See and answer requests from agents, or read the log of tool use")
    approvals.add_argument("action", nargs="?", choices=["list", "approve", "deny", "log"], default="list")
    approvals.add_argument("id", nargs="?", type=int)
    approvals.add_argument("--limit", type=int, default=50)

    evaluate = sub.add_parser("eval", help="Score local models on fixed tasks and compare runs")
    actions = evaluate.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Run the core suite")
    run.add_argument("--model", help="An installed model. The default is the main model")
    run.add_argument("--trials", type=int, default=1, help="Repeats per case, to even out luck")
    run.add_argument("--think", action=argparse.BooleanOptionalAction, default=None)
    actions.add_parser("list", help="List saved runs")
    show = actions.add_parser("show", help="Show every answer of one run")
    show.add_argument("id")
    compare = actions.add_parser("compare", help="List which cases got better or worse")
    compare.add_argument("before")
    compare.add_argument("after")
