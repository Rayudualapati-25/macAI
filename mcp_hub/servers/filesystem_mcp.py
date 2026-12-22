"""Native MCP Server 1/5: filesystem_mcp — Safe file inspection, search, creation & editing."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp_hub.servers.common import project_root, safe_resolve

READABLE_EXTS = {
    ".md", ".txt", ".json", ".yaml", ".yml", ".py", ".sh", ".csv",
    ".tex", ".bib", ".toml", ".ini", ".html", ".css", ".js",
}
# Not evaluations/ or monitoring/: an agent must not edit its own tests or run records.
WRITABLE_SUBDIRS = ("knowledge", "experiments")
SKIP_DIRS = {".venv", ".git", "__pycache__", ".DS_Store"}
MAX_READ_BYTES = 256_000
MAX_WRITE_BYTES = 512_000


def _ensure_not_hidden_internal(path: Path, root: Path) -> None:
    parts = path.relative_to(root).parts
    if any(p in SKIP_DIRS for p in parts):
        raise ValueError(f"Access to internal directory is denied: {'/'.join(parts)}")


def _ensure_writable_area(path: Path, root: Path) -> None:
    rel_parts = path.relative_to(root).parts
    if not rel_parts or rel_parts[0] not in WRITABLE_SUBDIRS:
        raise ValueError(
            f"Write/edit restricted to permitted workspaces {list(WRITABLE_SUBDIRS)}; got '{'/'.join(rel_parts)}'."
        )


def fs_list_dir(subpath: str = "", max_depth: int = 2) -> list[str]:
    root = project_root()
    target = safe_resolve(root, subpath, must_exist=True, allow_root_empty=True)
    if not target.is_dir():
        raise ValueError(f"Not a directory: {subpath or '.'}")
    max_depth = max(1, min(int(max_depth), 4))
    out: list[str] = []
    for item in sorted(target.rglob("*")):
        rel_to_target = item.relative_to(target).parts
        if any(p in SKIP_DIRS for p in rel_to_target) or len(rel_to_target) > max_depth:
            continue
        suffix = "/" if item.is_dir() else ""
        out.append(item.relative_to(root).as_posix() + suffix)
        if len(out) >= 250:
            break
    return out


def fs_read_file(rel_path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
    root = project_root()
    path = safe_resolve(root, rel_path, allowed_exts=READABLE_EXTS, must_exist=True)
    _ensure_not_hidden_internal(path, root)
    if not path.is_file():
        raise ValueError(f"Not a regular file: {rel_path}")
    if path.stat().st_size > MAX_READ_BYTES * 4:
        raise ValueError("File exceeds safe text read cap (1 MB).")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    s = max(1, int(start_line))
    e = min(len(lines), max(s, min(int(end_line), s + 399)))
    excerpt = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))[:MAX_READ_BYTES]
    return {
        "path": path.relative_to(root).as_posix(),
        "total_lines": len(lines),
        "start_line": s,
        "end_line": e,
        "content": excerpt,
    }


def fs_search_text(query: str, subpath: str = "", limit: int = 20) -> list[dict[str, Any]]:
    if not query or not query.strip():
        raise ValueError("Search query must be non-empty.")
    root = project_root()
    base = safe_resolve(root, subpath, must_exist=True, allow_root_empty=True)
    limit = max(1, min(int(limit), 50))
    q_low = query.casefold()
    hits: list[dict[str, Any]] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in READABLE_EXTS:
            continue
        real = path.resolve()
        if not real.is_relative_to(root) or any(p in SKIP_DIRS for p in real.relative_to(root).parts):
            continue
        if path.stat().st_size > MAX_READ_BYTES * 2:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            if q_low in line.casefold():
                hits.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "line": idx,
                        "text": line[:400],
                    }
                )
                if len(hits) >= limit:
                    return hits
    return hits


def fs_write_file(rel_path: str, content: str, overwrite: bool = False) -> dict[str, Any]:
    root = project_root()
    path = safe_resolve(root, rel_path, allowed_exts=READABLE_EXTS, must_exist=False)
    _ensure_not_hidden_internal(path, root)
    _ensure_writable_area(path, root)
    raw = content.encode("utf-8")
    if len(raw) > MAX_WRITE_BYTES:
        raise ValueError(f"Content exceeds {MAX_WRITE_BYTES} byte limit.")
    if path.exists() and not overwrite:
        raise ValueError(f"File already exists: {rel_path}. Pass overwrite=True to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": path.relative_to(root).as_posix(), "bytes": len(raw), "overwritten": overwrite}


def fs_edit_file(rel_path: str, target: str, replacement: str) -> dict[str, Any]:
    if not target:
        raise ValueError("Target string must be non-empty.")
    root = project_root()
    path = safe_resolve(root, rel_path, allowed_exts=READABLE_EXTS, must_exist=True)
    _ensure_not_hidden_internal(path, root)
    _ensure_writable_area(path, root)
    original = path.read_text(encoding="utf-8")
    count = original.count(target)
    if count == 0:
        raise ValueError("Target text not found in file.")
    updated = original.replace(target, replacement)
    path.write_text(updated, encoding="utf-8")
    return {"path": path.relative_to(root).as_posix(), "replacements": count}


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("filesystem_mcp", log_level="WARNING")

    @mcp.tool()
    def list_directory(subpath: str = "", max_depth: int = 2) -> list[str]:
        """List permitted files and folders inside Personal-AI."""
        return fs_list_dir(subpath=subpath, max_depth=max_depth)

    @mcp.tool()
    def read_file(rel_path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
        """Read a line-numbered text/code excerpt from a permitted file."""
        return fs_read_file(rel_path=rel_path, start_line=start_line, end_line=end_line)

    @mcp.tool()
    def search_files(query: str, subpath: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """Case-insensitive substring search across permitted text/code files."""
        return fs_search_text(query=query, subpath=subpath, limit=limit)

    @mcp.tool()
    def write_file(rel_path: str, content: str, overwrite: bool = False) -> dict[str, Any]:
        """Create or overwrite a file inside knowledge/ or experiments/."""
        return fs_write_file(rel_path=rel_path, content=content, overwrite=overwrite)

    @mcp.tool()
    def edit_file(rel_path: str, target: str, replacement: str) -> dict[str, Any]:
        """Replace exact target text inside a writable workspace file."""
        return fs_edit_file(rel_path=rel_path, target=target, replacement=replacement)

    return mcp


if __name__ == "__main__":
    _build_server().run(transport="stdio")
