# Personal-AI — System Architecture & Vision Blueprint

## 1. Local AI Operating Layer

```
                 Your AI Command Centre
                   Web UI / CLI / API
                           │
                Custom Agent Orchestrator
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
      Planning         Execution        Verification
         │                 │                 │
         └─────────────────┼─────────────────┘
                           │
               Model Manager + Model Router
                    Ollama / Local LLM
                           │
              Custom MCP Hub (mcp_hub/)
                           │
      ┌────────┬───────────┼───────────┬────────┐
      │        │           │           │        │
    Files    Python     Browser       Git     macOS
      │        │           │           │        │
      └────────┴───────────┼───────────┴────────┘
                           │
             SQLite + NumPy Vector Memory
                           │
               macOS Native Automation
```

Everything runs locally on your **Apple M3 Max (64 GB Unified Memory)** with **zero third-party agent frameworks**.

---

## 2. Minimal Technology Stack

| Component | Technology | Phase |
|---|---|---:|
| LLM inference | Ollama (`qwen3.6:35b`, `qwen3.5:9b`, `qwen3-embedding:0.6b`) | 1 |
| Model routing & telemetry | Pure Python stdlib + SQLite | 1 |
| Agent engine | Custom Python planner / executor / verifier loop | 2 |
| MCP servers & client | Official `mcp` Python SDK + custom native stdio servers (`mcp_hub/`) | 3 |
| Persistent & vector memory | SQLite + NumPy cosine retrieval + `qwen3-embedding:0.6b` | 4 |
| Scheduling & automation | macOS `launchd`, AppleScript, Shortcuts, filesystem events | 5 |
| Multi-agent orchestration | Custom Python coordinator with per-agent roles & permissions | 6–7 |
| API & Dashboard | FastAPI + custom local web UI | 8 |
| Security & Evaluations | Least-privilege permissions, approval gates, sandbox, eval harness | 8 |
| Local AI training | Apple MLX & PyTorch MPS | Not built yet |

---

## 3. Core Modules Map

| Module | Location | Phase | Responsibility |
|---|---|---:|---|
| **Model Manager** | `core/model_manager.py` | 1 | Ollama HTTP/streaming client, thinking preservation, vision, embeddings, warmup/unload |
| **Model Router** | `core/model_router.py` | 1 | Complexity scoring, hardware-aware routing (`9B` vs `35B-A3B` vs `0.6B`), fallbacks |
| **Monitoring Engine** | `core/telemetry.py` + `monitoring/` | 1 & 8 | Tracks latency, tok/s, memory pressure, routing decisions, and errors in SQLite |
| **Planner** | `core/planner.py` | 2 | Breaks goals into structured, verifiable step graphs |
| **Execution Engine** | `core/executor.py` | 2 | Runs bounded agent loops and authorized Python/tool calls |
| **Verification Engine** | `core/verifier.py` | 2 | Validates outputs, citations, schemas, and invariants before acceptance |
| **Tool Registry** | `mcp_hub/registry/` | 3 | Discovers, catalogs, and versions local MCP tools |
| **MCP Client** | `mcp_hub/client/` | 3 | Connects agents to multiple stdio MCP servers over official SDK |
| **Memory Engine** | `memory/` (`episodic`, `semantic`, `persistent`) | 4 | Stores and retrieves cross-session research knowledge and vector chunks |
| **Task Scheduler** | `automation/` (`scheduler`, `events`, `workflows`) | 5 | Runs recurring `launchd` jobs and filesystem-triggered workflows |
| **Orchestrator** | `core/orchestrator.py` | 6 | Splits a goal into tasks, gives each to an agent, checks and combines the results |
| **Agents** | `agents/` | 7 | Each agent has its own instructions and a short list of tools; `literature.py` writes cited reports |
| **Permission Engine** | `security/` (`permissions`, `approvals`, `sandbox`) | 8 | Enforces least privilege, explicit approvals, and path/command boundaries |
| **Evaluations** | `evaluations/` | 8 | Scores models on fixed tasks, with a 95% range, and compares two runs |
| **API & Dashboard** | `api/`, `dashboard/` | 8 | Starts, shows and stops runs, collects approvals, and shows the brief, evaluations and system status |

### How a goal is handled

1. The planner splits the goal into tasks and chooses an agent for each. A goal for one agent skips this step.
2. The agent works in a bounded loop. It only sees its own tools, and each call goes through the Permission Engine.
3. The verifier checks each result. A rejected result goes back once with the reason.
4. The finished parts are combined and checked against the goal. If something could not be finished or checked, the answer says what and why, and keeps the drafts.

### What limits an agent

| Layer | Rule |
|---|---|
| Tool list | An agent can only call the tools its role needs |
| `config/permissions.json` | Each tool is allowed, asks first, or is refused. Unlisted tools are refused |
| Approvals | One request, one answer, with a time limit. Requests show every argument, with invisible characters spelled out |
| macOS sandbox | Python runs without network, other files or other programs. Git can only read its repository. LaTeX can only read the document's folder |
| Files | Access stays inside the project, without secrets and run records |
| Web | Pages are fetched over HTTPS from public addresses only |
| Dashboard | Listens on `127.0.0.1`, needs the secret in its link, and refuses requests from other sites |

---

## 4. Custom Native MCP Servers (`mcp_hub/servers/`)

- **Phase 3 (First 5 Core Servers):**
  1. `filesystem_mcp.py` — read, search, create, edit permitted files
  2. `terminal_mcp.py` — execute allowlisted shell commands
  3. `python_mcp.py` — run controlled Python experiments with timeout & capture
  4. `research_mcp.py` — search arXiv / Crossref APIs, collect papers, build BibTeX
  5. `macos_mcp.py` — open apps, check system status, notifications, approved Shortcuts
- **Phase 4–8 Expansion (7 Additional Servers):**
  6. `git_mcp.py` — read status, history and changes of your repositories
  7. `document_mcp.py` — PDF (`pdftotext`), LaTeX (`tectonic`), CSV, Markdown processing
  8. `memory_mcp.py` — query & update episodic/semantic/persistent memory
  9. `browser_mcp.py` — retrieve web pages and extract clean content
  10. `scheduler_mcp.py` — create and monitor `launchd` scheduled tasks
  11. `experiment_mcp.py` — run and compare evaluations of local models
  12. `hardware_mcp.py` — monitor M3 Max CPU, GPU, unified memory pressure, and disk

---

## 5. Long-Term Capabilities

Working today: 1, 2 (reports and small experiments), 4, 5 and 9. The others are goals.

1. **Personal AI Operating Layer** — single natural-language instruction triggers coordinated multi-tool workflows on macOS.
2. **Autonomous AI Research Laboratory** — continuous literature analysis, hypothesis generation, controlled experiments, and PhD-ready reports.
3. **Self-Expanding MCP Ecosystem** — propose, implement, isolate-test, and request approval for new MCP tools.
4. **Intelligent Local Model Router** *(live in Phase 1)* — complexity + hardware-aware routing logged to SQLite for empirical router research.
5. **Permanent Personal Intelligence** *(Phase 4)* — remembers projects, papers read, failed approaches, and key decisions.
6. **AI Software Engineering Department** — Architect, Developer, Tester, Security Reviewer, Optimizer, Docs, and Reviewer roles on local LLMs.
7. **Autonomous Experiment Engine** *(model comparisons work, plots and sweeps do not yet)* — reproducible benchmark sweeps with stats & plots across models and context lengths.
8. **Controlled Self-Improvement** — analyze failed tool traces, benchmark prompt/strategy edits, roll back regressions, require human approval.
9. **Intelligent Resource Management** *(started in Phase 1, expanded in Phase 5/8)* — monitor unified memory & disk, unload idle models, prevent overlapping heavy jobs.
