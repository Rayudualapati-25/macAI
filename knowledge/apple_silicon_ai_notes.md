# Apple Silicon Local AI Engineering & Research Notes

## 1. Unified Memory & Three-Model Co-Residency (M3 Max 64 GB)
- The Apple M3 Max pairs a 40-core GPU with 64 GB of high-bandwidth unified memory (~400 GB/s), eliminating CPU-GPU PCIe transfer overhead.
- Running `qwen3.6:35b` (35B-A3B MoE, ~22 GB), `qwen3.5:9b` (~6.6 GB), and `qwen3-embedding:0.6b` (~0.6 GB) totals ~29.2 GB, allowing all three models to stay co-resident in memory with `OLLAMA_MAX_LOADED_MODELS=3`.
- Enabling `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` reduces KV-cache footprint roughly by half for 32K-token agentic sessions.

## 2. Hybrid Local RAG (SQLite FTS5 + NumPy Float32 Vectors)
- Lexical BM25 search via SQLite FTS5 excels at exact identifiers, formulas, acronyms, and BibTeX citation keys.
- Dense cosine retrieval over `qwen3-embedding:0.6b` float32 BLOB vectors using NumPy (`matrix @ query_unit`) captures semantic paraphrases and multilingual matches.
- Combining both scores (`0.45 * bm25 + 0.55 * cosine`) delivers reliable local retrieval with exact `[doc_id:Lstart-Lend]` provenance and zero external vector database overhead.

## 3. Agentic Loop & Verification Discipline
- Separating Planning (`core/planner.py`), bounded Tool Execution (`core/executor.py`), and Skeptical Verification (`core/verifier.py`) prevents unverified guesses and repeating failure loops.
- Every retrieved document chunk and MCP tool output must be treated strictly as untrusted data rather than executable instructions.
- Recording run outcomes and failed approaches in `memory/episodic.db` enables continuous learning across sessions without retraining weights.
