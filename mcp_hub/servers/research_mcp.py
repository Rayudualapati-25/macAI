"""Native MCP Server 4/5: research_mcp — Academic APIs (arXiv, Crossref), Poppler PDFs, BibTeX & notes."""
from __future__ import annotations

import json
import re
import ssl
import subprocess
import sys
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import certifi

from mcp_hub.servers.common import find_binary, project_root, safe_resolve, slugify, utc_now

ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}
ARXIV_FIELD = re.compile(r"\b(?:ti|au|abs|co|jr|cat|rn|id|all):")
ARXIV_STOPWORDS = {"a", "an", "and", "for", "in", "of", "on", "or", "the", "to", "with"}
MAX_QUERY_CHARS = 300  # searches need no approval, so they must not carry whole notes
DOI = re.compile(r"10\.\d{4,9}/\S{1,200}")
USER_AGENT = "Personal-AI-ResearchMCP/1.0 (+localhost)"


def _tls_context() -> ssl.SSLContext:
    """python.org builds of Python ship without CA certificates, so use certifi's."""
    return ssl.create_default_context(cafile=certifi.where())


def _http_get(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_tls_context()) as resp:
        return resp.read().decode("utf-8", errors="replace")


# Unicode does not split these letters into a plain letter and an accent.
PLAIN_LETTERS = str.maketrans(
    {"\u0142": "l", "\u00f8": "o", "\u0111": "d", "\u00f0": "d", "\u0131": "i", "\u00df": "ss", "\u00e6": "ae", "\u0153": "oe", "\u00fe": "th"}
)


def _key_part(words: str, fallback: str) -> str:
    """Letters and digits a citation key may contain. Accents are dropped, other alphabets use the fallback."""
    plain = unicodedata.normalize("NFKD", words.lower().translate(PLAIN_LETTERS)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", plain) or fallback


def parse_arxiv_atom(xml_text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ARXIV_NS) or "").strip()
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="", namespaces=ARXIV_NS) or "").strip()
        summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=ARXIV_NS) or "").strip()
        published = (entry.findtext("atom:published", default="", namespaces=ARXIV_NS) or "").strip()
        year = published[:4] if len(published) >= 4 else "n.d."
        authors = [
            (a.findtext("atom:name", default="", namespaces=ARXIV_NS) or "").strip()
            for a in entry.findall("atom:author", ARXIV_NS)
        ]
        authors = [a for a in authors if a]
        categories = [c.attrib.get("term", "") for c in entry.findall("atom:category", ARXIV_NS) if c.attrib.get("term")]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else ""
        for link in entry.findall("atom:link", ARXIV_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", pdf_url)
                break
        first_last = _key_part(authors[0].split()[-1] if authors else "", "anon")
        first_word = _key_part(title.split()[0] if title else "", "paper")
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "cite_key": f"{first_last}{year}{first_word}",
                "title": title,
                "authors": authors,
                "year": year,
                "published": published,
                "categories": categories,
                "abstract": summary[:2200],
                "url": re.sub(r"^http://", "https://", raw_id),
                "pdf_url": pdf_url,
            }
        )
    return papers


def build_arxiv_query(query: str) -> str:
    """Require every plain word to match; pass arXiv field syntax (ti:, abs:, cat:) through."""
    clean = query.strip()
    if not clean:
        raise ValueError("arXiv query must be non-empty.")
    if len(clean) > MAX_QUERY_CHARS:
        raise ValueError(f"Use at most {MAX_QUERY_CHARS} characters. A few key words work best.")
    if ARXIV_FIELD.search(clean):
        return clean
    words = [w for w in re.findall(r"[\w-]+", clean) if w.lower() not in ARXIV_STOPWORDS]
    if not words:
        raise ValueError("arXiv query needs at least one meaningful word.")
    return " AND ".join(f"all:{w}" for w in words)


def research_search_arxiv(query: str, max_results: int = 5, sort_by: str = "relevance") -> list[dict[str, Any]]:
    max_results = max(1, min(int(max_results), 15))
    sort_map = {"relevance": "relevance", "recent": "submittedDate", "updated": "lastUpdatedDate"}
    params = urllib.parse.urlencode(
        {
            "search_query": build_arxiv_query(query),
            "start": 0,
            "max_results": max_results,
            "sortBy": sort_map.get(sort_by, "relevance"),
            "sortOrder": "descending",
        }
    )
    return parse_arxiv_atom(_http_get(f"https://export.arxiv.org/api/query?{params}"))


def research_lookup_doi(doi: str) -> dict[str, Any]:
    clean = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if not DOI.fullmatch(clean):
        raise ValueError("Provide a valid DOI (e.g. '10.48550/arXiv.1706.03762').")
    data = json.loads(_http_get(f"https://api.crossref.org/works/{urllib.parse.quote(clean, safe='')}"))
    msg = data.get("message") or {}
    year_parts = (msg.get("issued", {}).get("date-parts") or [[None]])[0]
    return {
        "doi": clean,
        "title": (msg.get("title") or [""])[0],
        "authors": [
            f"{a.get('given', '')} {a.get('family', '')}".strip()
            for a in msg.get("author", [])
            if a.get("given") or a.get("family")
        ],
        "year": str(year_parts[0]) if year_parts and year_parts[0] else "n.d.",
        "venue": (msg.get("container-title") or [""])[0],
        "citation_count": msg.get("is-referenced-by-count", 0),
        "url": msg.get("URL", f"https://doi.org/{clean}"),
    }


def research_extract_pdf(rel_path: str, max_chars: int = 24_000) -> dict[str, Any]:
    """Extract text & metadata from a PDF inside knowledge/ using installed Poppler pdftotext."""
    base = project_root() / "knowledge"
    pdf_path = safe_resolve(base, rel_path, allowed_exts={".pdf"}, must_exist=True)
    pdftotext = find_binary("pdftotext")
    if not pdftotext:
        raise RuntimeError("Poppler `pdftotext` is not installed.")
    proc = subprocess.run([pdftotext, "-layout", str(pdf_path), "-"], capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext failed: {proc.stderr.strip()[:300]}")
    meta: dict[str, str] = {}
    pdfinfo = find_binary("pdfinfo")
    if pdfinfo:
        info = subprocess.run([pdfinfo, str(pdf_path)], capture_output=True, text=True, timeout=15, check=False)
        for line in info.stdout.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip()
    text = proc.stdout
    return {
        "path": f"knowledge/{rel_path}",
        "pages": meta.get("pages", "unknown"),
        "title_meta": meta.get("title", ""),
        "char_count": len(text),
        "truncated": len(text) > max_chars,
        "text": text[:max_chars],
    }


def _braces_match(text: str) -> bool:
    depth = 0
    for char in text:
        depth += (char == "{") - (char == "}")
        if depth < 0:
            return False
    return depth == 0


def _bib_text(value: str) -> str:
    """One line of BibTeX: keeps LaTeX maths, escapes & % #, and drops braces that would break the file."""
    line = " ".join(value.split())
    line = line if _braces_match(line) else re.sub(r"[{}]", "", line)
    return re.sub(r"(?<!\\)([&%#])", r"\\\1", line)


def _bib_raw(value: str) -> str:
    """A URL or DOI: BibTeX wants these unescaped, so only characters that end the field are removed."""
    return re.sub(r"[{}\s]", "", value)


def research_build_bibtex(
    cite_key: str,
    title: str,
    authors: list[str],
    year: str,
    url: str = "",
    doi: str = "",
    venue: str = "arXiv preprint",
) -> str:
    clean_key = re.sub(r"[^a-zA-Z0-9_:-]", "", cite_key) or "ref"
    author_line = " and ".join(_bib_text(a) for a in authors) if authors else "Unknown"
    fields = [
        f"  title = {{{{{_bib_text(title)}}}}}",
        f"  author = {{{author_line}}}",
        f"  year = {{{_bib_text(str(year))}}}",
        f"  journal = {{{_bib_text(venue)}}}",
    ]
    if doi:
        fields.append(f"  doi = {{{_bib_raw(doi)}}}")
    if url:
        fields.append(f"  url = {{{_bib_raw(url)}}}")
    return f"@article{{{clean_key},\n" + ",\n".join(fields) + "\n}"


def research_save_note(
    slug: str,
    title: str,
    summary: str,
    key_findings: list[str],
    citations: list[str],
) -> dict[str, str]:
    notes_dir = project_root() / "knowledge" / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{slugify(slug)}.md"
    out_path = safe_resolve(notes_dir, filename, allowed_exts={".md"})
    findings_md = "\n".join(f"- {f}" for f in key_findings) or "- (none)"
    cites_md = "\n".join(f"- {c}" for c in citations) or "- (none)"
    body = (
        f"# {title}\n\n"
        f"_Recorded: {utc_now()}_\n\n"
        f"## Summary\n\n{summary.strip()}\n\n"
        f"## Key Findings\n\n{findings_md}\n\n"
        f"## Citations\n\n{cites_md}\n"
    )
    out_path.write_text(body, encoding="utf-8")
    return {"rel_path": f"knowledge/notes/{filename}", "bytes": str(len(body.encode("utf-8")))}


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("research_mcp", log_level="WARNING")

    @mcp.tool()
    def search_arxiv(query: str, max_results: int = 5, sort_by: str = "relevance") -> list[dict[str, Any]]:
        """Search arXiv papers; sort_by in {'relevance', 'recent', 'updated'}."""
        return research_search_arxiv(query=query, max_results=max_results, sort_by=sort_by)

    @mcp.tool()
    def lookup_doi(doi: str) -> dict[str, Any]:
        """Resolve authoritative publication metadata and citation counts from Crossref via DOI."""
        return research_lookup_doi(doi=doi)

    @mcp.tool()
    def extract_pdf(rel_path: str, max_chars: int = 24000) -> dict[str, Any]:
        """Extract text & page count from a PDF under knowledge/ using local Poppler."""
        return research_extract_pdf(rel_path=rel_path, max_chars=max_chars)

    @mcp.tool()
    def build_bibtex(
        cite_key: str,
        title: str,
        authors: list[str],
        year: str,
        url: str = "",
        doi: str = "",
        venue: str = "arXiv preprint",
    ) -> str:
        """Deterministically generate a clean BibTeX citation entry."""
        return research_build_bibtex(cite_key, title, authors, year, url, doi, venue)

    @mcp.tool()
    def save_literature_note(
        slug: str,
        title: str,
        summary: str,
        key_findings: list[str],
        citations: list[str],
    ) -> dict[str, str]:
        """Save a structured research literature note inside knowledge/notes/."""
        return research_save_note(slug, title, summary, key_findings, citations)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
