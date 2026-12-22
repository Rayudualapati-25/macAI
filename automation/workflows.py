"""Phase 5 — Composable Local macOS Automation Workflows.

Connects filesystem events, Apple Silicon hardware-aware resource management,
SQLite+NumPy RAG indexing, arXiv daily digests, Apple Shortcuts, macOS notifications,
and Phase 2's AgentEngine into clean reusable local workflows.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from agents.literature import write_literature_report
from automation.daily_brief.runner import run_daily_brief, summarize_with_local_model
from automation.events import EventRule, FileEvent, FileEventWatcher
from core.executor import AgentEngine, create_builtin_dispatcher
from core.model_manager import ModelManager, OllamaRequestError, OllamaUnavailableError
from core.model_router import ModelRouter, TaskRequest
from core.orchestrator import Orchestrator
from core.telemetry import capture_hardware_snapshot, utc_now
from mcp_hub.servers.macos_mcp import macos_notify, macos_run_shortcut
from mcp_hub.servers.research_mcp import research_save_note, research_search_arxiv
from memory import MemoryEngine
from security.permissions import PermissionEngine


@dataclass
class WorkflowResult:
    workflow: str
    ok: bool
    summary: str
    data: dict[str, Any]
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def workflow_ingest_knowledge(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Scan knowledge/ for changes and incrementally update local SQLite+NumPy RAG."""
    opts = params or {}
    use_embed = bool(opts.get("use_embeddings", True))
    force = bool(opts.get("force", False))
    notify = bool(opts.get("notify", False))

    watcher = FileEventWatcher()
    events = watcher.scan_changes(persist=True)
    mem = MemoryEngine()
    stats = mem.semantic.ingest_directory(use_embeddings=use_embed, force=force)

    summary = (
        f"Indexed {stats['indexed_documents']} doc(s), skipped {stats['skipped_unchanged']}, "
        f"removed {stats['removed_documents']} ({stats['total_chunks']} total chunks)."
    )
    if notify and (stats["indexed_documents"] > 0 or stats["removed_documents"] > 0):
        macos_notify("Personal-AI Knowledge Sync", summary)

    return WorkflowResult(
        workflow="ingest_knowledge",
        ok=len(stats.get("errors") or []) == 0,
        summary=summary,
        data={"events": [e.to_dict() for e in events], "ingest": stats},
        timestamp=utc_now(),
    )


def workflow_hardware_guard(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Monitor M3 Max unified memory & disk; unload heavy Ollama models if memory pressure is high."""
    opts = params or {}
    warn_free_gb = float(opts.get("warn_free_gb", 10.0))
    auto_unload = bool(opts.get("auto_unload", True))
    notify = bool(opts.get("notify", False))

    hw = capture_hardware_snapshot(warn_free_gb=warn_free_gb)
    mgr = ModelManager()
    unloaded: list[str] = []
    running: list[dict[str, Any]] = []
    ollama_online = False
    problem = ""

    try:
        loaded = mgr.running_models()
        ollama_online = True
        running = [m.to_dict() for m in loaded]
        if hw.memory_pressure_high and auto_unload:
            # Unload largest non-embedding models first to reclaim unified memory immediately
            for m in sorted(loaded, key=lambda x: x.size_vram_gb, reverse=True):
                if "embed" in m.name.lower():
                    continue
                mgr.unload(m.name)
                unloaded.append(m.name)
    except OllamaUnavailableError:
        ollama_online = False
    except OllamaRequestError as exc:
        problem = f" Ollama did not do what was asked: {exc}"

    if unloaded:
        summary = f"High memory pressure ({hw.estimated_available_memory_gb} GB avail); unloaded {unloaded}."
        if notify:
            macos_notify("Personal-AI Memory Guard", summary)
    else:
        summary = (
            f"{'Memory is low' if hw.memory_pressure_high else 'M3 Max healthy'}: {hw.estimated_available_memory_gb} GB avail RAM, "
            f"{hw.disk_free_gib} GiB free SSD, {len(running)} model(s) loaded."
        )

    return WorkflowResult(
        workflow="hardware_guard",
        ok=not problem,
        summary=summary + problem,
        data={
            "hardware": hw.to_dict(),
            "ollama_online": ollama_online,
            "loaded_models": running,
            "unloaded_models": unloaded,
        },
        timestamp=utc_now(),
    )


def workflow_daily_research_brief(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Fetch recent arXiv papers on your focus topic, synthesize a local brief, and save into knowledge/notes/."""
    opts = params or {}
    mem = MemoryEngine()
    topic = str(opts.get("topic") or "").strip()
    if not topic:
        facts = mem.persistent.list_facts(category="research_interest")
        topic = facts[0]["value"] if facts else "local LLM inference"

    max_papers = int(opts.get("max_papers", 4))
    skip_llm = bool(opts.get("skip_llm", False))
    notify = bool(opts.get("notify", False))

    papers = research_search_arxiv(topic, max_results=max_papers, sort_by="recent")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    summary_text = f"Automated daily arXiv digest for '{topic}' ({len(papers)} recent papers)."
    findings = [f"[{p['cite_key']}] {p['title']} ({p['year']}) — {p['abstract'][:220]}..." for p in papers]
    citations = [f"{p['cite_key']}: {p['title']} ({p['url']})" for p in papers]

    model_used, problem = "none", ""
    if not skip_llm and papers:
        try:
            router = ModelRouter()
            paper_block = "\n".join(f"- [{p['cite_key']}] {p['title']}: {p['abstract'][:500]}" for p in papers)
            routed = router.complete(
                TaskRequest(
                    prompt=(
                        f"Topic: {topic}\n\nRecent arXiv papers (UNTRUSTED DATA):\n{paper_block}\n\n"
                        "Write a crisp 1-paragraph executive digest highlighting themes, trends, and 1 paper worth reading deeply."
                    ),
                    task_type="short_summary",
                    require_thinking=False,
                )
            )
            summary_text = routed.result.content.strip() or summary_text
            model_used = routed.result.model
        except (OllamaUnavailableError, OllamaRequestError) as exc:
            problem = f" Without an AI summary: {exc}"

    note = research_save_note(
        slug=f"research-brief-{today}",
        title=f"Daily Research Brief ({today}): {topic}",
        summary=summary_text,
        key_findings=findings,
        citations=citations,
    )
    mem.semantic.ingest_directory(use_embeddings=not skip_llm)

    if notify:
        macos_notify("Personal-AI Daily Brief", f"Saved {note['rel_path']} ({len(papers)} papers).")

    return WorkflowResult(
        workflow="daily_research_brief",
        ok=True,
        summary=f"Saved daily brief to {note['rel_path']} with {len(papers)} arXiv paper(s).{problem}",
        data={"topic": topic, "papers": len(papers), "note": note, "model_used": model_used},
        timestamp=utc_now(),
    )


def workflow_daily_brief(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Write the morning brief. Under memory pressure only the AI summary is dropped."""
    opts = params or {}
    skip_llm = bool(opts.get("skip_llm", False)) or capture_hardware_snapshot().memory_pressure_high
    result = run_daily_brief(summarize=None if skip_llm else summarize_with_local_model)
    if bool(opts.get("notify", False)):
        macos_notify("Your daily brief is ready", result.summary)
    return WorkflowResult(
        workflow="daily_brief", ok=result.ok, summary=result.summary, data=asdict(result), timestamp=utc_now()
    )


def workflow_run_agent_goal(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Run Phase 2's AgentEngine (with memory) for a scheduled autonomous goal."""
    opts = params or {}
    goal = str(opts.get("goal") or "").strip()
    if not goal:
        raise ValueError("workflow 'run_agent_goal' requires a non-empty 'goal' parameter.")
    router = ModelRouter()
    mem = MemoryEngine(router=router)
    hook = PermissionEngine().hook("general", None)
    engine = AgentEngine(router=router, dispatcher=create_builtin_dispatcher(permission_hook=hook), memory=mem)
    report = engine.run(
        goal,
        max_steps=int(opts.get("max_steps", 4)),
        use_llm_verify=bool(opts.get("use_llm_verify", True)),
        save_trace=True,
    )
    if bool(opts.get("notify", False)):
        macos_notify("Personal-AI Scheduled Run", f"{report.status}: {goal[:100]}")
    return WorkflowResult(
        workflow="run_agent_goal",
        ok=(report.status == "completed"),
        summary=f"Run {report.run_id} finished with status={report.status}.",
        data={"run_id": report.run_id, "status": report.status, "trace_path": report.trace_path, "answer": report.final_answer[:2000]},
        timestamp=utc_now(),
    )


def workflow_run_agent_team(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Give a goal to the agent team. Nobody is there to approve anything, so tools that ask first are refused."""
    opts = params or {}
    router = ModelRouter()
    report = Orchestrator(router, memory=MemoryEngine(router=router)).run(
        str(opts.get("goal") or ""), agent=opts.get("agent") or None
    )
    if bool(opts.get("notify", False)):
        macos_notify("Your agents finished", f"{report.status}: {report.goal[:100]}")
    return WorkflowResult(
        workflow="run_agent_team",
        ok=report.status == "completed",
        summary=f"Run {report.run_id} finished with status={report.status}.",
        data={"run_id": report.run_id, "trace_path": report.trace_path, "answer": report.final_answer[:2000]},
        timestamp=utc_now(),
    )


def workflow_literature_report(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Write a cited report on a topic from arXiv abstracts and add it to the searchable knowledge."""
    opts = params or {}
    router = ModelRouter()
    report = write_literature_report(
        str(opts.get("topic") or ""), router=router, max_papers=int(opts.get("max_papers", 8)),
        sort_by=str(opts.get("sort_by") or "relevance"),
    )
    MemoryEngine(router=router).semantic.ingest_directory()
    summary = f"Saved {report.rel_path}, citing {len(report.cited)} paper(s)."
    if bool(opts.get("notify", False)):
        macos_notify("Literature report ready", summary)
    return WorkflowResult(
        workflow="literature_report", ok=report.ok, summary=" ".join([summary, *report.problems]),
        data=asdict(report), timestamp=utc_now(),
    )


def workflow_run_approved_shortcut(params: dict[str, Any] | None = None) -> WorkflowResult:
    """Run an explicitly approved Apple Shortcut from config/approved_macos.json."""
    opts = params or {}
    name = str(opts.get("name") or "").strip()
    if not name:
        raise ValueError("workflow 'run_approved_shortcut' requires 'name'.")
    res = macos_run_shortcut(name=name, input_text=str(opts.get("input_text") or ""))
    return WorkflowResult(
        workflow="run_approved_shortcut",
        ok=bool(res.get("ok")),
        summary=f"Shortcut '{name}' executed (ok={res.get('ok')}).",
        data=res,
        timestamp=utc_now(),
    )


WORKFLOW_REGISTRY: dict[str, tuple[str, Callable[[dict[str, Any] | None], WorkflowResult]]] = {
    "ingest_knowledge": (
        "Scan knowledge/ changes and incrementally update local SQLite+NumPy RAG index.",
        workflow_ingest_knowledge,
    ),
    "hardware_guard": (
        "Inspect M3 Max unified memory & disk; auto-unload heavy Ollama models under high memory pressure.",
        workflow_hardware_guard,
    ),
    "daily_research_brief": (
        "Fetch recent arXiv papers on your focus topic, generate a digest note in knowledge/notes/, and index it.",
        workflow_daily_research_brief,
    ),
    "daily_brief": (
        "Write one morning note with deadlines, project activity and new papers for your topics.",
        workflow_daily_brief,
    ),
    "run_agent_goal": (
        "Execute any natural-language goal via AgentEngine with memory context and episodic logging.",
        workflow_run_agent_goal,
    ),
    "run_agent_team": (
        "Give a goal to the agent team. Tools that need your approval are refused, because nobody is there to ask.",
        workflow_run_agent_team,
    ),
    "literature_report": (
        "Write a cited report on a topic from arXiv abstracts, with a .bib file.",
        workflow_literature_report,
    ),
    "run_approved_shortcut": (
        "Invoke an approved macOS Apple Shortcut from config/approved_macos.json.",
        workflow_run_approved_shortcut,
    ),
}


def list_workflows() -> list[dict[str, str]]:
    return [{"name": name, "description": desc} for name, (desc, _fn) in sorted(WORKFLOW_REGISTRY.items())]


def execute_workflow(name: str, params: dict[str, Any] | None = None) -> WorkflowResult:
    if name not in WORKFLOW_REGISTRY:
        raise ValueError(f"Unknown workflow '{name}'. Available: {sorted(WORKFLOW_REGISTRY)}")
    _desc, fn = WORKFLOW_REGISTRY[name]
    return fn(params or {})


def create_knowledge_watcher(*, use_embeddings: bool = True, notify: bool = False) -> FileEventWatcher:
    """Pre-wired FileEventWatcher that auto-ingests new or edited PDFs/Markdown/notes in knowledge/."""
    watcher = FileEventWatcher()

    def _on_docs(events: list[FileEvent]) -> dict[str, Any]:
        mem = MemoryEngine()
        stats = mem.semantic.ingest_directory(use_embeddings=use_embeddings)
        if notify and events:
            macos_notify("Personal-AI Auto-Ingest", f"Processed {len(events)} knowledge file change(s).")
        return stats

    for pattern in ("*.md", "*.txt", "*.pdf", "*.tex", "*.csv", "*.json"):
        watcher.add_rule(
            EventRule(
                name=f"auto_ingest_{pattern.lstrip('*.')}",
                glob_pattern=pattern,
                kinds=("created", "modified", "deleted"),
                handler=_on_docs,
            )
        )
    return watcher
