# Personal-AI — Local AI Operating Layer for Apple Silicon

A from-scratch, zero-framework personal AI operating system built specifically for your **Apple M3 Max (16-core CPU, 40-core GPU, 64 GB Unified Memory)**.  
The models and your data stay on this Mac: **Ollama**, custom Python, **Official MCP SDK**, **SQLite + NumPy**, **FastAPI** and **macOS `launchd` / AppleScript / Shortcuts**. The internet is only used for paper searches (arXiv, Crossref), web pages you approve, and downloading models or LaTeX packages.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the system diagram, the core modules and the 12 native MCP servers.

---

## Start

Run these in the project folder:

```bash
make setup        # once: creates the Python environment and tests it
make ollama       # keep this running: the local model server with this project's settings
make dashboard    # in a second terminal: opens the dashboard in your browser
```

In the dashboard you give your agents tasks, watch them work, answer their requests, keep deadlines, read the daily brief and compare models. It only answers on this Mac, through the private link it prints.

---

## 8-Phase Build Progress

| Phase | Milestone | Status |
|---:|---|---|
| **1** | **Local LLM inference engine and model router** (`core/model_manager.py`, `core/model_router.py`, `core/telemetry.py`, `core/cli.py`) | **Done** |
| **2** | **Agent execution loop from scratch** (`core/planner.py`, `core/executor.py`, `core/verifier.py`) | **Done** |
| **3** | **Custom MCP client and five native MCP servers** (`mcp_hub/`: `filesystem_mcp`, `terminal_mcp`, `python_mcp`, `research_mcp`, `macos_mcp`, plus `memory_mcp`) | **Done** |
| **4** | **Persistent memory and local RAG** (`memory/`: episodic, semantic SQLite+NumPy+`qwen3-embedding:0.6b`, persistent) | **Done** |
| **5** | **macOS scheduling and automation** (`automation/`: `launchd` scheduler, filesystem events, workflows, `scheduler_mcp`) | **Done** |
| **6** | **Multi-agent orchestration** (`core/orchestrator.py`: plans a goal, hands each task to an agent, checks and combines the results) | **Done** |
| **7** | **Specialised agents** (`agents/`: general, research, coding, experiment, system, reviewer, and cited literature reports) | **Done** |
| **8** | **Security, benchmarking and dashboard** (`security/`, `evaluations/`, `api/`, `dashboard/`) | **Done** |

Not built yet: improving its own prompts, writing its own tools, a full software team of agents, and training models with MLX or PyTorch.

---

## Agents

| Agent | For |
|---|---|
| `general` | Questions, explanations, writing, sums, your saved notes |
| `research` | Papers on arXiv, DOIs, PDFs and notes in `knowledge/`, references |
| `coding` | Writing, testing and fixing code, reading git repositories |
| `experiment` | Small numerical experiments, statistics, CSV files, comparing models |
| `system` | Memory, disk, running models, scheduled jobs, approved apps and Shortcuts |
| `reviewer` | Checking another agent's result |

```bash
.venv/bin/python -m core.cli agents                                     # what each agent does and which tools it may use
.venv/bin/python -m core.cli orchestrate "Your goal"                    # the team plans it, does it and checks it
.venv/bin/python -m core.cli orchestrate "Your goal" --agent coding     # one agent only
.venv/bin/python -m core.cli literature "efficient vision transformers" # a report with references, saved in knowledge/notes/
```

A literature report is written from abstracts, not full papers. Every reference in square brackets is compared with the papers that were found, and the report says so if one is not among them.

---

## What agents may do

[`config/permissions.json`](./config/permissions.json) decides for every tool:

- **Allowed:** reading project files, sums, paper searches, and Python in a sandbox without network, other files or programs.
- **Asks you first:** anything that changes files, memory or settings, starts an app or a longer job, opens a web address or reads the clipboard. You see the complete request and answer in the dashboard, in the terminal, or with `approvals`.
- **Refused:** everything not on the list.

```bash
.venv/bin/python -m core.cli approvals              # requests that are waiting
.venv/bin/python -m core.cli approvals approve 3    # or: deny 3
.venv/bin/python -m core.cli approvals log          # every tool an agent used or was refused
```

**Read a request before you allow it.** Text in a web page, a paper or a file can contain instructions for the model, and local models often follow them: without thinking, `qwen3:14b` followed 15 of 20 in our test, in spite of a warning next to the text. The approvals and the sandbox protect you, not the model's judgement. Paper searches need no approval, so the words an agent searches for do leave this Mac.

---

## Comparing models

`make eval` scores a model on 14 small tasks: using tools, ignoring commands hidden in text, extracting facts, citing, following a format, writing code, and choosing the right agent.

```bash
.venv/bin/python -m core.cli eval run --model qwen3:14b --trials 3 --think    # or --no-think
.venv/bin/python -m core.cli eval list
.venv/bin/python -m core.cli eval compare BEFORE_ID AFTER_ID
```

Results on an M3 Max with 64 GB, three tries per task:

| Model | Passed | 95% range | Median time per task | Speed |
|---|---:|---:|---:|---:|
| `qwen3:14b`, thinking first | 39 of 42 (93%) | 69–99% | 9.1 s | 33 tokens/s |
| `qwen3:14b` | 33 of 42 (79%) | 52–92% | 1.9 s | 41 tokens/s |
| `llama3.2:3b` | 27 of 42 (64%) | 39–84% | 0.7 s | 141 tokens/s |

Fourteen tasks can only separate models that differ a lot. In all three runs the planner gave a plain coding task to more agents than it needs; `--agent coding` avoids that.

---

## Daily Brief

One local note each morning: upcoming deadlines, what changed in your projects, and new arXiv papers you haven't been shown before.

```bash
.venv/bin/python -m core.cli brief                                          # write and print today's brief
.venv/bin/python -m core.cli brief --add-deadline "Paper due" 2027-01-15        # --remove-deadline takes it away again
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

`make models` downloads them. Until then the router uses the best installed model it finds, such as `qwen3:14b`, and searches in `knowledge/` compare words, not meaning.

---

## All Commands, Phase by Phase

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

# 8. Phase 3 — Inspect the 12 native MCP servers and smoke-test live stdio handshakes
.venv/bin/python -m core.cli mcp-servers
make mcp-test
.venv/bin/python -m core.cli tools --mcp

# 9. Phase 4 — Index local knowledge/ into SQLite+NumPy hybrid RAG & manage persistent personal memory
make ingest
.venv/bin/python -m core.cli rag-search "Three-Model Co-Residency M3 Max"
.venv/bin/python -m core.cli memory fact research_interest primary "Local LLM systems & Apple Silicon AI"
.venv/bin/python -m core.cli memory project "Personal-AI" "Local AI OS on M3 Max" --next-step "Personalise the base"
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
