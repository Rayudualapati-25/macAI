"""MCP server: document_mcp. Reads PDFs, notes, LaTeX and CSV files in knowledge/, and compiles LaTeX."""
from __future__ import annotations

import csv
import itertools
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.locks import one_at_a_time
from mcp_hub.servers.common import find_binary, project_root, safe_resolve
from memory.semantic import PDF_EXTS, TEXT_EXTS, extract_document_text
from security.sandbox import confine, own_folders_only

MAX_DOCUMENTS = 200
MAX_READ_CHARS = 20_000
MAX_CSV_ROWS = 200_000
MISSING = {"", "nan", "na", "n/a", "null", "none"}
LATEX_TIMEOUT_SECONDS = 150
# A document can write into the package cache while it is compiled, so this tool does not use yours.
LATEX_CACHE = Path.home() / "Library" / "Caches" / "Personal-AI" / "Tectonic"


def _base() -> Path:
    return project_root() / "knowledge"


def list_documents() -> list[dict[str, Any]]:
    base = _base()
    files = (
        p for p in sorted(base.rglob("*"))
        if p.is_file() and p.suffix.lower() in TEXT_EXTS | PDF_EXTS
        and not any(part.startswith(".") for part in p.relative_to(base).parts)
    )
    return [
        {"path": p.relative_to(base).as_posix(), "kilobytes": round(p.stat().st_size / 1024, 1)}
        for p in itertools.islice(files, MAX_DOCUMENTS)
    ]


def read_document(rel_path: str, start: int = 0, max_chars: int = 12_000) -> dict[str, Any]:
    path = safe_resolve(_base(), rel_path, allowed_exts=TEXT_EXTS | PDF_EXTS, must_exist=True)
    text = extract_document_text(path)
    first = max(0, int(start))
    last = first + max(1, min(int(max_chars), MAX_READ_CHARS))
    return {
        "path": rel_path,
        "text": text[first:last],
        "total_chars": len(text),
        "next_start": last if last < len(text) else None,
    }


def _summarize_column(values: list[str]) -> dict[str, Any]:
    present = [v for v in values if v.strip().casefold() not in MISSING]
    base = {"missing": len(values) - len(present)}
    try:
        numbers = [float(v) for v in present]
    except ValueError:
        counts = Counter(present)
        return {**base, "distinct": len(counts), "most_common": [[v, n] for v, n in counts.most_common(3)]}
    finite = [n for n in numbers if math.isfinite(n)]
    if len(finite) < len(numbers):
        base = {**base, "infinite": len(numbers) - len(finite)}
    if not finite:
        return base
    return {
        **base,
        "mean": round(statistics.fmean(finite), 6),
        "stdev": round(statistics.stdev(finite), 6) if len(finite) > 1 else None,
        "min": min(finite),
        "max": max(finite),
    }


def _column_names(header: list[str]) -> list[str]:
    """Every column gets its own name, so that none hides another."""
    names: dict[str, None] = {}
    numbers: defaultdict[str, Iterator[int]] = defaultdict(lambda: itertools.count(2))
    for position, text in enumerate(header, start=1):
        wanted = name = text.strip() or f"column {position}"
        while name in names:
            name = f"{wanted} ({next(numbers[wanted])})"
        names[name] = None
    return list(names)


def summarize_csv(rel_path: str) -> dict[str, Any]:
    path = safe_resolve(_base(), rel_path, allowed_exts={".csv"}, must_exist=True)
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        rows = list(itertools.islice(reader, MAX_CSV_ROWS + 1))
    if not header:
        raise ValueError(f"{rel_path} is empty.")
    kept = rows[:MAX_CSV_ROWS]
    columns = {
        name: _summarize_column([row[i] if i < len(row) else "" for row in kept])
        for i, name in enumerate(_column_names(header))
    }
    return {"path": rel_path, "rows": len(kept), "truncated": len(rows) > MAX_CSV_ROWS, "columns": columns}


def _package_cache() -> Path:
    """The tool's own package cache. It starts as a copy of yours, because the first download takes minutes."""
    yours = Path(os.environ.get("TECTONIC_CACHE_DIR") or Path.home() / "Library" / "Caches" / "Tectonic")
    LATEX_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with one_at_a_time(LATEX_CACHE.parent):
        if yours.is_dir() and not LATEX_CACHE.exists():
            unfinished = LATEX_CACHE.with_suffix(".part")
            shutil.rmtree(unfinished, ignore_errors=True)
            shutil.copytree(yours, unfinished)
            unfinished.rename(LATEX_CACHE)
        LATEX_CACHE.mkdir(exist_ok=True)
    return LATEX_CACHE.resolve()


def compile_latex(rel_path: str) -> dict[str, Any]:
    path = safe_resolve(_base(), rel_path, allowed_exts={".tex"}, must_exist=True)
    tectonic = find_binary("tectonic")
    if not tectonic:
        raise RuntimeError("tectonic is not installed (brew install tectonic).")
    cache = _package_cache()
    fonts = Path.home() / "Library" / "Fonts"
    # --untrusted stops LaTeX from running programs, but not from reading or writing files. It may therefore
    # only read the document's own folder, and it writes to a temporary one.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".latex-") as folder:
        output = Path(folder).resolve()
        rules = own_folders_only(readable=(path.parent, fonts), writable=(output, cache))
        proc = subprocess.run(
            confine([tectonic, "--untrusted", "--outdir", str(output), str(path)], *rules),
            cwd=path.parent, env={**os.environ, "TECTONIC_CACHE_DIR": str(cache)},
            capture_output=True, text=True, errors="replace", timeout=LATEX_TIMEOUT_SECONDS, check=False,
        )
        made = output / f"{path.stem}.pdf"
        ok = proc.returncode == 0 and made.is_file()
        if ok:
            made.replace(path.with_suffix(".pdf"))
    return {"ok": ok, "pdf": Path(rel_path).with_suffix(".pdf").as_posix() if ok else None, "log": proc.stderr[-4000:]}


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("document_mcp", log_level="WARNING")

    @mcp.tool(name="list_documents")
    def documents() -> list[dict[str, Any]]:
        """List readable files in knowledge/ (PDF, Markdown, text, LaTeX, CSV)."""
        return list_documents()

    @mcp.tool(name="read_document")
    def read(rel_path: str, start: int = 0, max_chars: int = 12000) -> dict[str, Any]:
        """Read part of a document in knowledge/. Continue from next_start until it is null."""
        return read_document(rel_path, start, max_chars)

    @mcp.tool(name="summarize_csv")
    def csv_summary(rel_path: str) -> dict[str, Any]:
        """Exact row count, missing values and per-column statistics for a CSV file in knowledge/."""
        return summarize_csv(rel_path)

    @mcp.tool(name="compile_latex")
    def latex(rel_path: str) -> dict[str, Any]:
        """Compile a .tex file in knowledge/ to a PDF beside it."""
        return compile_latex(rel_path)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
