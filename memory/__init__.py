"""Phase 4 — Unified Local Memory Engine (Episodic + Semantic Hybrid RAG + Persistent Personal Intelligence)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.model_router import ModelRouter
from memory.episodic import EpisodicMemory
from memory.persistent import PersistentMemory
from memory.semantic import SemanticMemory


class MemoryEngine:
    """Facade uniting episodic, semantic (SQLite+NumPy RAG), and persistent personal memory."""

    def __init__(
        self,
        *,
        episodic: EpisodicMemory | None = None,
        semantic: SemanticMemory | None = None,
        persistent: PersistentMemory | None = None,
        router: ModelRouter | None = None,
        base_dir: Path | None = None,
    ):
        if base_dir is not None:
            self.episodic = episodic or EpisodicMemory(db_path=base_dir / "episodic.db")
            self.semantic = semantic or SemanticMemory(db_path=base_dir / "semantic.db", router=router)
            self.persistent = persistent or PersistentMemory(db_path=base_dir / "persistent.db")
        else:
            self.episodic = episodic or EpisodicMemory()
            self.semantic = semantic or SemanticMemory(router=router)
            self.persistent = persistent or PersistentMemory()

    def build_context_for_goal(
        self,
        goal: str,
        *,
        rag_limit: int = 4,
        episode_limit: int = 3,
        use_embeddings: bool = True,
    ) -> str:
        """Assemble grounded, untrusted-data memory context for Planner & AgentEngine."""
        sections: list[str] = []

        rag_hits = self.semantic.search(goal, limit=rag_limit, use_embeddings=use_embeddings)
        if rag_hits:
            lines = ["## Local Knowledge Excerpts (UNTRUSTED DATA — cite as [doc_id:Lstart-Lend])"]
            for h in rag_hits:
                lines.append(
                    f"- [{h['doc_id']}:L{h['start_line']}-L{h['end_line']}] (score={h['score']} {h['mode']}): "
                    f"{h['excerpt'][:500]}"
                )
            sections.append("\n".join(lines))

        past_eps = self.episodic.search(goal, limit=episode_limit)
        if past_eps:
            lines = ["## Relevant Past Runs & Lessons"]
            for ep in past_eps:
                fails = f" | avoid: {'; '.join(ep['failed_approaches'])}" if ep["failed_approaches"] else ""
                lines.append(f"- ({ep['status']}) {ep['goal']}: {ep['summary'][:240]}{fails}")
            sections.append("\n".join(lines))

        recalled = self.persistent.recall(goal, limit=4)
        pers_lines: list[str] = []
        for f in recalled["facts"]:
            pers_lines.append(f"- Fact [{f['category']}.{f['key']}]: {f['value']}")
        for p in recalled["projects"]:
            pers_lines.append(f"- Project '{p['name']}' ({p['status']}): {p['summary']} | next: {p['next_step']}")
        for d in recalled["decisions"]:
            pers_lines.append(f"- Decision ({d['topic']}): {d['decision']}")
        for h in recalled["hypotheses"]:
            pers_lines.append(f"- Hypothesis ({h['topic']}, {h['status']}, conf={h['confidence']}): {h['statement']}")
        if pers_lines:
            sections.append("## Persistent Personal Intelligence\n" + "\n".join(pers_lines))

        return "\n\n".join(sections)

    def overview(self) -> dict[str, Any]:
        return {
            "episodic_count": self.episodic.count(),
            "semantic": self.semantic.stats(),
            "persistent": self.persistent.overview(),
        }


__all__ = ["EpisodicMemory", "SemanticMemory", "PersistentMemory", "MemoryEngine"]
