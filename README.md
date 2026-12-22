# Personal-AI — Local AI Operating Layer for Apple Silicon

A from-scratch, zero-framework personal AI operating system built specifically for your **Apple M3 Max (16-core CPU, 40-core GPU, 64 GB Unified Memory)**.  
Everything runs locally: **Ollama**, custom Python, **Official MCP SDK**, **SQLite + NumPy**, **FastAPI**, **macOS `launchd` / AppleScript / Shortcuts**, and **MLX / PyTorch MPS**.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the complete system diagram, 11 core modules, 12 native MCP servers, and 12 long-term capabilities.

---

## 8-Phase Build Progress

| Phase | Milestone | Status |
|---:|---|---|
| **1** | **Local LLM inference engine and model router** (`core/model_manager.py`, `core/model_router.py`, `core/telemetry.py`, `core/cli.py`) | **Done** |
| **2** | **Agent execution loop from scratch** (`core/planner.py`, `core/executor.py`, `core/verifier.py`) | **Done** |
| **3** | **Custom MCP client and five native MCP servers** (`mcp_hub/`: `filesystem_mcp`, `terminal_mcp`, `python_mcp`, `research_mcp`, `macos_mcp`, plus `memory_mcp`) | **Done** |
| **4** | **Persistent memory and local RAG** (`memory/`: episodic, semantic SQLite+NumPy+`qwen3-embedding:0.6b`, persistent) | **Done** |
| **5** | **macOS scheduling and automation** (`automation/`: `launchd` scheduler, filesystem events, workflows, `scheduler_mcp`) | **Done** |
| 6 | Multi-agent orchestration (`core/orchestrator.py` + specialized agent roles) | Next |
| 7 | Research-specific agents (`agents/research_agent.py`, `experiment_agent.py`, `coding_agent.py`, `system_agent.py`) | Planned |
| 8 | Security, benchmarking and dashboard (`security/`, `evaluations/`, `api/` FastAPI, `dashboard/` Web UI) | Planned |

---

## Daily Brief

One local note each morning: upcoming deadlines, what changed in your projects, and new arXiv papers you haven't been shown before.

```bash
.venv/bin/python -m core.cli brief                                          # write and print today's brief
.venv/bin/python -m core.cli brief --add-deadline "Paper due" 2027-01-15
.venv/bin/python -m core.cli automate schedule seed                         # register the daily 08:00 job
.venv/bin/python -m core.cli automate schedule install morning_research_brief   # turn it on
```

Put your own topics and folders in `config/daily_brief.local.json`, which overrides `config/daily_brief.json` and is never committed. Topics use [arXiv query syntax](https://info.arxiv.org/help/api/user-manual.html#query_details). Notes are saved in `knowledge/notes/`, also never committed. The AI summary needs Ollama running; everything else works without it.

---

## Model Configuration (M3 Max 64 GB — ~29 GB Total)

All three models fit **simultaneously** in 64 GB unified memory (`OLLAMA_MAX_LOADED_MODELS=3`) so switching between fast background tasks, heavy reasoning, and semantic retrieval has **zero reload latency**:

| Tier | Ollama Model Tag | Approx Disk | Role |
|---|---|---:|---|
| `main` | `qwen3.6:35b` *(35B-A3B MoE)* | ~22 GB | Main intelligence, complex reasoning, coding, multimodal, multi-turn thinking preservation |
| `fast` | `qwen3.5:9b` | ~6.6 GB | Lightweight classification, tagging, quick summaries, background tasks, fast multimodal |
| `embed` | `qwen3-embedding:0.6b` | ~0.6 GB | Semantic memory & vector retrieval |

---

## Phase 1 Quickstart (Run in Your Terminal)

```bash
git clone https://github.com/Rayudualapati-25/macAI.git && cd macAI

# 1. Create isolated venv & run Phase 1 unit tests
make setup

# 2. Pull the 3-model M3 Max lineup (~29 GB total; checks free SSD space first)
#    (You can also test immediately using your already-cached qwen3:14b fallback!)
make models

# 3. Inspect hardware, Ollama status, and active model routing
.venv/bin/python -m core.cli status

# 4. Watch the Model Router classify & score different prompts (no inference needed)
.venv/bin/python -m core.cli route "Rename these 5 PDF filenames to snake_case"
.venv/bin/python -m core.cli route "Design a falsifiable ablation study comparing KV cache quantization and MoE routing latency"

# 5. Chat through the router (auto-selects 9B vs 35B-A3B + streams tokens + logs metrics to SQLite)
.venv/bin/python -m core.cli chat "Summarize the difference between prefill and decode latency on Apple Silicon." --stream

# 6. Warm up models, benchmark 9B vs 35B-A3B, and inspect logged routing/latency history
.venv/bin/python -m core.cli bench --trials 2
.venv/bin/python -m core.cli history

# 7. Phase 2 — Inspect tools, generate a structured plan, and run the Plan -> Execute -> Verify agent loop
.venv/bin/python -m core.cli tools
.venv/bin/python -m core.cli plan "Check my Mac's available unified memory and calculate how many GB remain if a 22 GB model is loaded"
.venv/bin/python -m core.cli run "Check my Mac's available unified memory and calculate how many GB remain if a 22 GB model is loaded"

# 8. Phase 3 — Inspect native MCP servers, smoke-test live stdio handshakes, and run the Agent Engine with all 5 MCP servers attached!
.venv/bin/python -m core.cli mcp-servers
make mcp-test
.venv/bin/python -m core.cli tools --mcp
# 9. Phase 4 — Index local knowledge/ into SQLite+NumPy hybrid RAG & manage persistent personal memory
make ingest
.venv/bin/python -m core.cli rag-search "Three-Model Co-Residency M3 Max"
.venv/bin/python -m core.cli memory fact research_interest primary "Local LLM systems & Apple Silicon AI"
.venv/bin/python -m core.cli memory project "Personal-AI" "Local AI OS on M3 Max" --next-step "Build Phase 5 macOS automation"
.venv/bin/python -m core.cli memory overview
# 10. Phase 5 — Local macOS workflows, filesystem watcher, and launchd scheduler
.venv/bin/python -m core.cli automate workflows
.venv/bin/python -m core.cli automate run hardware_guard
.venv/bin/python -m core.cli automate watch --once
.venv/bin/python -m core.cli automate schedule seed
.venv/bin/python -m core.cli automate schedule render
# Optional: activate a job in macOS launchd when ready:
# .venv/bin/python -m core.cli automate schedule install knowledge_watcher
```

> **Note on `mcp_hub/`:** We named the local MCP directory `mcp_hub/` instead of `mcp/` so Python's `import mcp` always resolves cleanly to the official `mcp` Python SDK without shadowing.
