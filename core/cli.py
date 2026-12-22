#!/usr/bin/env python3
"""Personal-AI command line. Commands for the agent team and evaluations are in core/cli_ops.py."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from automation.daily_brief.deadlines import add_deadline, remove_deadline
from automation.scheduler import TaskScheduler
from automation.workflows import create_knowledge_watcher, execute_workflow, list_workflows
from core import cli_ops
from core.errors import NotFoundError
from core.executor import AgentEngine, ExecutionBudget, create_builtin_dispatcher
from core.model_manager import ModelManager, encode_image_b64
from core.model_router import ModelRouter, TaskRequest
from core.planner import Planner
from core.telemetry import MetricsStore, capture_hardware_snapshot, project_root
from mcp_hub.client.mcp_client import SyncMCPBridge, smoke_test_servers
from mcp_hub.registry.tool_registry import MCPToolRegistry
from memory import MemoryEngine
from security.permissions import PermissionEngine


def _cosine(a: list[float], b: list[float]) -> float:
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    return round(dot / (na * nb), 4) if na and nb else 0.0


def cmd_status(manager: ModelManager, router: ModelRouter) -> int:
    hw = capture_hardware_snapshot()
    online = manager.health()
    installed = [m.to_dict() for m in manager.list_models()] if online else []
    loaded = [m.to_dict() for m in manager.running_models()] if online else []
    installed_names = [m["name"] for m in installed] if online else None

    tier_map = {}
    for tier in ("main", "fast", "embed"):
        dec = router.route(TaskRequest(prompt="status probe", force_tier=tier), installed_models=installed_names, loaded_models=[], hardware=hw)
        tier_map[tier] = {
            "configured": dec.configured_model,
            "resolved": dec.selected_model,
            "fallback_used": dec.fallback_used,
        }

    print(
        json.dumps(
            {
                "hardware": hw.to_dict(),
                "ollama_url": manager.base_url,
                "ollama_online": online,
                "installed_models": installed,
                "loaded_in_memory": loaded,
                "tier_resolution": tier_map,
            },
            indent=2,
        )
    )
    return 0


def cmd_bench(manager: ModelManager, router: ModelRouter, models: list[str], trials: int, context: int, think: bool) -> int:
    installed = [m.name for m in manager.list_models()]
    targets = models or [m for m in installed if "embed" not in m.lower()][:3]
    if not targets:
        raise RuntimeError("No chat models installed in Ollama. Run `make models` first.")
    missing = sorted(set(targets) - set(installed))
    if missing:
        raise RuntimeError(f"Models not installed: {missing}")

    prompt = (
        "Explain in 4 concise bullets why Mixture-of-Experts models with Q8_0 KV cache "
        "perform efficiently on Apple M3 Max 64 GB unified memory."
    )
    rows = []
    for model in targets:
        print(f"Warming up {model} (ctx={context}, think={think})...", file=sys.stderr)
        manager.chat(model, [{"role": "user", "content": prompt}], context=context, max_tokens=256, temperature=0, think=think)
        for trial in range(1, trials + 1):
            req = TaskRequest(
                prompt=prompt,
                explicit_model=model,
                task_type="benchmark",
                context=context,
                max_tokens=512,
                temperature=0.0,
                require_thinking=think,
            )
            routed = router.complete(req, log_metrics=True)
            r = routed.result
            row = {
                "model": model,
                "trial": trial,
                "context": context,
                "think": think,
                "wall_seconds": r.wall_seconds,
                "load_seconds": r.load_seconds,
                "prompt_eval_seconds": r.prompt_eval_seconds,
                "prompt_tokens": r.prompt_tokens,
                "output_tokens": r.output_tokens,
                "decode_tokens_per_sec": r.decode_tokens_per_sec,
                "thinking_chars": len(r.thinking),
                "content_chars": len(r.content),
            }
            rows.append(row)
            print(json.dumps(row))

    exp_dir = project_root() / "experiments" / "runs"
    exp_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = exp_dir / f"phase1-bench-{stamp}.json"
    out.write_text(json.dumps({"prompt": prompt, "trials": rows}, indent=2), encoding="utf-8")
    print(f"Saved benchmark report -> {out}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="personal-ai", description="Personal-AI: a local AI assistant for this Mac")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Inspect M3 Max hardware, Ollama status, loaded models, and tier routing")
    sub.add_parser("models", help="List installed Ollama models with sizes and quantizations")

    p_tools = sub.add_parser("tools", help="List registered tools available to the Agent Engine")
    p_tools.add_argument("--mcp", action="store_true", help="Also connect to live native MCP servers and list their tools")
    p_tools.add_argument("--servers", nargs="*", default=None, help="Optional subset of MCP server names")

    sub.add_parser("mcp-servers", help="List configured native MCP servers from mcp_hub/registry/servers.json")

    p_mcptest = sub.add_parser("mcp-test", help="Start, handshake, and smoke-test live native MCP servers")
    p_mcptest.add_argument("--servers", nargs="*", default=None, help="Optional subset of MCP server names")

    p_plan = sub.add_parser("plan", help="Decompose a goal into a validated JSON step plan")
    p_plan.add_argument("goal")
    p_plan.add_argument("--max-steps", type=int, default=5)
    p_plan.add_argument("--tier", default=None, choices=["main", "fast"])
    p_plan.add_argument("--model", default=None)

    p_run = sub.add_parser("run", help="Execute a goal via Plan -> Execute (tools) -> Verify loop")
    p_run.add_argument("goal")
    p_run.add_argument("--mcp", action="store_true", help="Attach live native MCP servers to the Agent Engine")
    p_run.add_argument("--use-memory", action="store_true", help="Inject local RAG/memory context and log episode")
    p_run.add_argument("--servers", nargs="*", default=None, help="Optional subset of MCP servers when --mcp is set")
    p_run.add_argument("--max-steps", type=int, default=5)
    p_run.add_argument("--max-rounds", type=int, default=6)
    p_run.add_argument("--retries", type=int, default=1)
    p_run.add_argument("--no-llm-verify", action="store_true", help="Run deterministic verification only")
    p_run.add_argument("--tier", default=None, choices=["main", "fast"])
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--json", action="store_true", dest="json_output", help="Emit full AgentRunReport JSON")

    p_ing = sub.add_parser("ingest", help="Index knowledge/ documents into SQLite FTS5 + NumPy vector RAG")
    p_ing.add_argument("--force", action="store_true")
    p_ing.add_argument("--no-embed", action="store_true")

    p_rag = sub.add_parser("rag-search", help="Run local hybrid RAG search over knowledge/")
    p_rag.add_argument("query")
    p_rag.add_argument("--limit", type=int, default=6)
    p_rag.add_argument("--no-embed", action="store_true")

    p_mem = sub.add_parser("memory", help="Inspect and manage episodic, semantic, and persistent personal memory")
    mem_sub = p_mem.add_subparsers(dest="mem_cmd", required=True)
    mem_sub.add_parser("overview", help="Show counts and active projects across all 3 memory stores")
    p_mrec = mem_sub.add_parser("recall", help="Search across semantic RAG, episodes, and persistent facts")
    p_mrec.add_argument("query")
    p_mfact = mem_sub.add_parser("fact", help="Save or update a persistent personal fact")
    p_mfact.add_argument("category")
    p_mfact.add_argument("key")
    p_mfact.add_argument("value")
    p_mdec = mem_sub.add_parser("decision", help="Record an architectural or research decision")
    p_mdec.add_argument("topic")
    p_mdec.add_argument("decision")
    p_mdec.add_argument("--rationale", default="")
    p_mdec.add_argument("--alternatives", default="")
    p_mproj = mem_sub.add_parser("project", help="Create or update a tracked project")
    p_mproj.add_argument("name")
    p_mproj.add_argument("summary")
    p_mproj.add_argument("--status", default="active", choices=["active", "paused", "unfinished", "completed"])
    p_mproj.add_argument("--next-step", default="")
    p_mhyp = mem_sub.add_parser("hypothesis", help="Add a falsifiable research hypothesis")
    p_mhyp.add_argument("topic")
    p_mhyp.add_argument("statement")
    p_mhyp.add_argument("--confidence", type=float, default=0.5)
    p_mep = mem_sub.add_parser("episodes", help="Show recent episodic memory entries")
    p_mep.add_argument("--limit", type=int, default=10)

    p_brief = sub.add_parser("brief", help="Write and print today's brief, or change its deadlines")
    p_brief.add_argument("--no-llm", action="store_true", help="Skip the local AI summary")
    p_deadline = p_brief.add_mutually_exclusive_group()
    p_deadline.add_argument("--add-deadline", nargs=2, metavar=("TITLE", "YYYY-MM-DD"))
    p_deadline.add_argument("--remove-deadline", nargs=2, metavar=("TITLE", "YYYY-MM-DD"))

    p_auto = sub.add_parser("automate", help="Phase 5 macOS workflows, filesystem watcher, and launchd scheduler")
    auto_sub = p_auto.add_subparsers(dest="auto_cmd", required=True)
    auto_sub.add_parser("workflows", help="List available local automation workflows")

    p_arun = auto_sub.add_parser("run", help="Run a local automation workflow immediately")
    p_arun.add_argument("workflow")
    p_arun.add_argument("--params", default="{}", help="Optional JSON object of workflow parameters")

    p_awatch = auto_sub.add_parser("watch", help="Watch knowledge/ for file changes and auto-ingest into RAG")
    p_awatch.add_argument("--once", action="store_true", help="Scan once and exit (ideal for launchd WatchPaths)")
    p_awatch.add_argument("--interval", type=float, default=2.0)
    p_awatch.add_argument("--no-embed", action="store_true")
    p_awatch.add_argument("--notify", action="store_true")

    p_asched = auto_sub.add_parser("schedule", help="Manage scheduled jobs and macOS launchd plists")
    sched_sub = p_asched.add_subparsers(dest="sched_cmd", required=True)
    sched_sub.add_parser("seed", help="Seed the 3 default M3 Max automation jobs")
    sched_sub.add_parser("list", help="List scheduled jobs")
    p_srend = sched_sub.add_parser("render", help="Render Apple launchd .plist files into automation/launchd/")
    p_srend.add_argument("job_id", nargs="?", default=None)
    p_sinst = sched_sub.add_parser("install", help="Install & load a job plist into ~/Library/LaunchAgents/")
    p_sinst.add_argument("job_id")
    p_sinst.add_argument("--no-load", action="store_true")
    p_suninst = sched_sub.add_parser("uninstall", help="Unload & remove a job plist from ~/Library/LaunchAgents/")
    p_suninst.add_argument("job_id")
    p_srun = sched_sub.add_parser("run", help="Run a scheduled job now and log result")
    p_srun.add_argument("job_id")
    p_shist = sched_sub.add_parser("history", help="Show recent scheduled job run logs")
    p_shist.add_argument("--job-id", default="")
    p_shist.add_argument("--limit", type=int, default=20)

    p_route = sub.add_parser("route", help="Dry-run the Model Router to inspect complexity score and model choice")
    p_route.add_argument("prompt")
    p_route.add_argument("--task", default="auto")
    p_route.add_argument("--tier", default=None, choices=["main", "fast", "embed"])
    p_route.add_argument("--tools", action="store_true", help="Simulate tool-calling prompt")
    p_route.add_argument("--prefer-latency", action="store_true")

    p_chat = sub.add_parser("chat", help="Send a prompt through the Model Router to local Ollama")
    p_chat.add_argument("prompt")
    p_chat.add_argument("--task", default="auto")
    p_chat.add_argument("--tier", default=None, choices=["main", "fast"])
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--image", default=None, help="Optional path to an image for multimodal Qwen 3.5/3.6")
    p_chat.add_argument("--stream", action="store_true")
    p_chat.add_argument("--json", action="store_true", dest="json_mode")
    p_chat.add_argument("--think", dest="think", action="store_true", default=None)
    p_chat.add_argument("--no-think", dest="think", action="store_false")
    p_chat.add_argument("--prefer-latency", action="store_true")

    p_embed = sub.add_parser("embed", help="Embed 1+ texts with qwen3-embedding:0.6b (shows cosine similarity if 2+)")
    p_embed.add_argument("texts", nargs="+")
    p_embed.add_argument("--model", default=None)

    p_bench = sub.add_parser("bench", help="Benchmark local models and log results to SQLite + experiments/runs/")
    p_bench.add_argument("models", nargs="*")
    p_bench.add_argument("--trials", type=int, default=2)
    p_bench.add_argument("--context", type=int, default=16384)
    p_bench.add_argument("--think", action="store_true")

    p_warm = sub.add_parser("warmup", help="Preload a tier (main|fast|embed) or explicit model into unified memory")
    p_warm.add_argument("target", nargs="?", default="fast")

    p_unload = sub.add_parser("unload", help="Evict a model from unified memory (`keep_alive: 0`)")
    p_unload.add_argument("model")

    p_hist = sub.add_parser("history", help="Show recent routed inference telemetry and per-model summary")
    p_hist.add_argument("--limit", type=int, default=15)

    cli_ops.add_parsers(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    manager = ModelManager()
    metrics = MetricsStore()
    router = ModelRouter(manager=manager, metrics=metrics)

    try:
        if args.cmd in cli_ops.COMMANDS:
            return cli_ops.COMMANDS[args.cmd](args, router)
        if args.cmd == "status":
            return cmd_status(manager, router)
        if args.cmd == "models":
            print(json.dumps([m.to_dict() for m in manager.list_models()], indent=2))
            return 0
        if args.cmd == "tools":
            dispatcher = create_builtin_dispatcher()
            cm = SyncMCPBridge(server_names=args.servers) if args.mcp else nullcontext(None)
            with cm as bridge:
                if bridge is not None:
                    bridge.register_into(dispatcher)
                print(
                    json.dumps(
                        [
                            {
                                "name": t.name,
                                "source": t.source,
                                "read_only": t.read_only,
                                "description": t.description,
                                "parameters": t.parameters,
                            }
                            for t in dispatcher.list_tools()
                        ],
                        indent=2,
                    )
                )
            return 0
        if args.cmd == "mcp-servers":
            reg = MCPToolRegistry()
            print(json.dumps([s.to_dict() for s in reg.list_servers()], indent=2))
            return 0
        if args.cmd == "mcp-test":
            res = asyncio.run(smoke_test_servers(server_names=args.servers))
            print(json.dumps(res, indent=2))
            return 0 if (res["smoke_checks"] and all(res["smoke_checks"].values())) else 1
        if args.cmd == "plan":
            dispatcher = create_builtin_dispatcher()
            planner = Planner(router)
            plan = planner.create_plan(
                args.goal,
                available_tools=dispatcher.ollama_schemas(),
                max_steps=args.max_steps,
                force_tier=args.tier,
                explicit_model=args.model,
            )
            print(json.dumps(plan.to_dict(), indent=2))
            return 0
        if args.cmd == "run":
            permissions = PermissionEngine(ask=cli_ops.terminal_prompt())
            dispatcher = create_builtin_dispatcher(permission_hook=permissions.hook("general", None))
            mem_engine = MemoryEngine(router=router) if args.use_memory else None
            cm = SyncMCPBridge(server_names=args.servers) if args.mcp else nullcontext(None)
            with cm as bridge:
                if bridge is not None:
                    bridge.register_into(dispatcher)
                engine = AgentEngine(
                    router=router,
                    dispatcher=dispatcher,
                    budget=ExecutionBudget(max_rounds_per_step=args.max_rounds),
                    memory=mem_engine,
                )
                report = engine.run(
                    args.goal,
                    max_steps=args.max_steps,
                    max_step_retries=args.retries,
                    use_llm_verify=not args.no_llm_verify,
                    force_tier=args.tier,
                    explicit_model=args.model,
                    verbose=not args.json_output,
                )
            if args.json_output:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print(report.final_answer)
                print(
                    f"\n[run={report.run_id} status={report.status} steps={len(report.step_records)} "
                    f"verdict={report.final_verification.verdict} wall={report.total_wall_seconds}s "
                    f"trace={report.trace_path}]",
                    file=sys.stderr,
                )
            return 0 if report.status == "completed" else 1
        if args.cmd == "ingest":
            mem_engine = MemoryEngine(router=router)
            res = mem_engine.semantic.ingest_directory(use_embeddings=not args.no_embed, force=args.force)
            print(json.dumps(res, indent=2))
            return 0
        if args.cmd == "rag-search":
            mem_engine = MemoryEngine(router=router)
            hits = mem_engine.semantic.search(args.query, limit=args.limit, use_embeddings=not args.no_embed)
            print(json.dumps(hits, indent=2))
            return 0
        if args.cmd == "memory":
            mem_engine = MemoryEngine(router=router)
            if args.mem_cmd == "overview":
                print(json.dumps(mem_engine.overview(), indent=2))
            elif args.mem_cmd == "recall":
                print(
                    json.dumps(
                        {
                            "semantic": mem_engine.semantic.search(args.query, limit=5),
                            "episodes": mem_engine.episodic.search(args.query, limit=5),
                            "persistent": mem_engine.persistent.recall(args.query, limit=5),
                        },
                        indent=2,
                    )
                )
            elif args.mem_cmd == "fact":
                print(json.dumps(mem_engine.persistent.set_fact(args.category, args.key, args.value), indent=2))
            elif args.mem_cmd == "decision":
                print(
                    json.dumps(
                        mem_engine.persistent.record_decision(
                            topic=args.topic,
                            decision=args.decision,
                            rationale=args.rationale,
                            alternatives=args.alternatives,
                        ),
                        indent=2,
                    )
                )
            elif args.mem_cmd == "project":
                print(
                    json.dumps(
                        mem_engine.persistent.upsert_project(
                            name=args.name,
                            summary=args.summary,
                            status=args.status,
                            next_step=args.next_step,
                        ),
                        indent=2,
                    )
                )
            elif args.mem_cmd == "hypothesis":
                print(
                    json.dumps(
                        mem_engine.persistent.add_hypothesis(
                            topic=args.topic,
                            statement=args.statement,
                            confidence=args.confidence,
                        ),
                        indent=2,
                    )
                )
            elif args.mem_cmd == "episodes":
                print(json.dumps(mem_engine.episodic.recent(limit=args.limit), indent=2))
            return 0
        if args.cmd == "brief":
            if args.add_deadline:
                deadline = add_deadline(*args.add_deadline)
                print(f"Added: {deadline.title}, due {deadline.due}")
                return 0
            if args.remove_deadline:
                deadline = remove_deadline(*args.remove_deadline)
                print(f"Removed: {deadline.title}, due {deadline.due}")
                return 0
            brief = execute_workflow("daily_brief", {"skip_llm": args.no_llm})
            print((project_root() / brief.data["rel_path"]).read_text(encoding="utf-8"))
            return 0 if brief.ok else 1
        if args.cmd == "automate":
            if args.auto_cmd == "workflows":
                print(json.dumps(list_workflows(), indent=2))
                return 0
            if args.auto_cmd == "run":
                params = json.loads(args.params)
                res = execute_workflow(args.workflow, params)
                print(json.dumps(res.to_dict(), indent=2))
                return 0 if res.ok else 1
            if args.auto_cmd == "watch":
                watcher = create_knowledge_watcher(use_embeddings=not args.no_embed, notify=args.notify)
                if args.once:
                    print(json.dumps(watcher.scan_and_dispatch(), indent=2))
                else:
                    print(f"Watching {watcher.watch_dir} every {args.interval}s (Ctrl-C to stop)...", file=sys.stderr)
                    watcher.watch_loop(
                        interval_seconds=args.interval,
                        on_cycle=lambda ev: print(json.dumps(ev, indent=2), flush=True),
                    )
                return 0
            if args.auto_cmd == "schedule":
                sched = TaskScheduler()
                if args.sched_cmd == "seed":
                    print(json.dumps(sched.seed_default_jobs(), indent=2))
                elif args.sched_cmd == "list":
                    print(json.dumps(sched.list_jobs(), indent=2))
                elif args.sched_cmd == "render":
                    print(json.dumps({"rendered": sched.render_plists(job_id=args.job_id)}, indent=2))
                elif args.sched_cmd == "install":
                    print(json.dumps(sched.install_launchd(args.job_id, load_now=not args.no_load), indent=2))
                elif args.sched_cmd == "uninstall":
                    print(json.dumps(sched.uninstall_launchd(args.job_id), indent=2))
                elif args.sched_cmd == "run":
                    res = sched.run_job_now(args.job_id)
                    print(json.dumps(res, indent=2))
                    return 0 if res.get("ok") else 1
                elif args.sched_cmd == "history":
                    print(json.dumps(sched.recent_runs(job_id=args.job_id, limit=args.limit), indent=2))
                return 0
        if args.cmd == "route":
            fake_tools = [{"type": "function", "function": {"name": "sample"}}] if args.tools else None
            req = TaskRequest(
                prompt=args.prompt,
                task_type=args.task,
                force_tier=args.tier,
                tools=fake_tools,
                prefer_latency=args.prefer_latency,
            )
            print(json.dumps(router.route(req).to_dict(), indent=2))
            return 0
        if args.cmd == "chat":
            images = [encode_image_b64(args.image)] if args.image else None
            req = TaskRequest(
                prompt=args.prompt,
                task_type=args.task,
                force_tier=args.tier,
                explicit_model=args.model,
                images=images,
                require_thinking=args.think,
                response_format="json" if args.json_mode else None,
                prefer_latency=args.prefer_latency,
            )
            if args.stream:
                decision, stream = router.stream(req)
                print(
                    f"[route tier={decision.tier} model={decision.selected_model} score={decision.complexity.score}]",
                    file=sys.stderr,
                )
                final = None
                for chunk in stream:
                    if chunk.delta:
                        print(chunk.delta, end="", flush=True)
                    if chunk.done:
                        final = chunk.final_result
                print()
                if final:
                    print(
                        f"[wall={final.wall_seconds}s ttft={final.ttft_seconds}s tok/s={final.decode_tokens_per_sec}]",
                        file=sys.stderr,
                    )
            else:
                routed = router.complete(req)
                print(routed.result.content)
                print(
                    f"\n[tier={routed.decision.tier} model={routed.decision.selected_model} "
                    f"score={routed.decision.complexity.score} wall={routed.result.wall_seconds}s "
                    f"tok/s={routed.result.decode_tokens_per_sec}]",
                    file=sys.stderr,
                )
            return 0
        if args.cmd == "embed":
            decision, vectors = router.embed(args.texts, explicit_model=args.model)
            out: dict[str, object] = {
                "model": decision.selected_model,
                "count": len(vectors),
                "dimensions": len(vectors[0]) if vectors else 0,
            }
            if len(vectors) >= 2:
                out["cosine_similarity_0_1"] = _cosine(vectors[0], vectors[1])
            print(json.dumps(out, indent=2))
            return 0
        if args.cmd == "bench":
            return cmd_bench(manager, router, args.models, args.trials, args.context, args.think)
        if args.cmd == "warmup":
            if args.target in ("main", "fast", "embed"):
                dec = router.route(TaskRequest(prompt="warmup", force_tier=args.target))
                model_name, ctx = dec.selected_model, dec.context
            else:
                model_name, ctx = args.target, None
            manager.warmup(model_name, context=ctx)
            print(f"Warmed up {model_name}")
            return 0
        if args.cmd == "unload":
            manager.unload(args.model)
            print(f"Unloaded {args.model} from unified memory.")
            return 0
        if args.cmd == "history":
            print(json.dumps({"summary": metrics.summary_by_model(), "recent": metrics.recent(args.limit)}, indent=2))
            return 0
        return 0
    except (RuntimeError, ValueError, OSError, NotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
