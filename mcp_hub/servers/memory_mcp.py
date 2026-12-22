"""Native MCP Server 6: memory_mcp — Hybrid RAG, Episodic Memory & Persistent Personal Intelligence."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memory import MemoryEngine


def _engine() -> MemoryEngine:
    return MemoryEngine()


def memory_rag_search(query: str, limit: int = 6, use_embeddings: bool = True) -> list[dict[str, Any]]:
    return _engine().semantic.search(query=query, limit=limit, use_embeddings=use_embeddings)


def memory_ingest_knowledge(force: bool = False, use_embeddings: bool = True) -> dict[str, Any]:
    return _engine().semantic.ingest_directory(use_embeddings=use_embeddings, force=force)


def memory_recall_all(query: str) -> dict[str, Any]:
    eng = _engine()
    return {
        "semantic_hits": eng.semantic.search(query, limit=5),
        "episodes": eng.episodic.search(query, limit=5),
        "persistent": eng.persistent.recall(query, limit=5),
    }


def memory_overview() -> dict[str, Any]:
    return _engine().overview()


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("memory_mcp", log_level="WARNING")

    @mcp.tool()
    def rag_search(query: str, limit: int = 6) -> list[dict[str, Any]]:
        """Hybrid semantic + FTS5 BM25 retrieval over local knowledge/ papers and notes with line citations."""
        return memory_rag_search(query=query, limit=limit, use_embeddings=True)

    @mcp.tool()
    def ingest_knowledge(force: bool = False) -> dict[str, Any]:
        """Incrementally index Markdown, text, TeX, CSV, and PDFs inside knowledge/ using qwen3-embedding:0.6b."""
        return memory_ingest_knowledge(force=force, use_embeddings=True)

    @mcp.tool()
    def recall_personal_memory(query: str) -> dict[str, Any]:
        """Search across semantic RAG, past run episodes, and persistent facts/papers/decisions/projects/hypotheses."""
        return memory_recall_all(query=query)

    @mcp.tool()
    def get_failed_approaches(topic: str = "", limit: int = 8) -> list[dict[str, Any]]:
        """Inspect previously failed approaches and lessons learned so you don't repeat mistakes."""
        return _engine().episodic.failed_approaches(topic=topic, limit=limit)

    @mcp.tool()
    def save_fact(category: str, key: str, value: str) -> dict[str, Any]:
        """Store or update an approved persistent personal fact (e.g. research_interest, hardware, preference)."""
        return _engine().persistent.set_fact(category=category, key=key, value=value, source="agent")

    @mcp.tool()
    def save_paper(
        cite_key: str,
        title: str,
        authors: str = "",
        year: str = "",
        url: str = "",
        status: str = "read",
        takeaways: str = "",
    ) -> dict[str, Any]:
        """Track a research paper in persistent memory (status: to_read|reading|read|cited)."""
        return _engine().persistent.upsert_paper(
            cite_key=cite_key, title=title, authors=authors, year=year, url=url, status=status, takeaways=takeaways
        )

    @mcp.tool()
    def save_decision(topic: str, decision: str, rationale: str = "", alternatives: str = "") -> dict[str, Any]:
        """Log an architectural or research decision with its rationale and rejected alternatives."""
        return _engine().persistent.record_decision(
            topic=topic, decision=decision, rationale=rationale, alternatives=alternatives
        )

    @mcp.tool()
    def save_hypothesis(topic: str, statement: str, confidence: float = 0.5, notes: str = "") -> dict[str, Any]:
        """Record a falsifiable research hypothesis in persistent memory."""
        return _engine().persistent.add_hypothesis(topic=topic, statement=statement, confidence=confidence, notes=notes)

    @mcp.tool()
    def get_memory_overview() -> dict[str, Any]:
        """Return counts and status across episodic, semantic RAG, and persistent memory databases."""
        return memory_overview()

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
