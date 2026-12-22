"""Finds and reads papers. For a full cited review, see agents/literature.py."""
from agents.base import AgentProfile

PROFILE = AgentProfile(
    name="research",
    description="Finding papers on arXiv, looking up DOIs, reading PDFs and notes in knowledge/, comparing studies, hypotheses, references.",
    instructions=(
        "You are a research assistant. Search before you answer. Name the source of every claim as [cite_key] or a link "
        "that a tool returned, and never cite a paper you have not found with a tool. Separate what a paper reports from "
        "your own reading of it, and say when you have only seen the abstract."
    ),
    servers=("research_mcp", "document_mcp", "memory_mcp", "browser_mcp"),
    tools=frozenset({
        "search_arxiv", "lookup_doi", "build_bibtex", "list_documents", "read_document", "compile_latex",
        "rag_search", "recall_personal_memory", "get_failed_approaches", "fetch_page",
        "save_literature_note", "save_paper", "save_hypothesis",
    }),
    tool_timeout_seconds=180.0,
)
