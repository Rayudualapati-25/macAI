"""Phase 4 — Semantic Memory & Local Hybrid RAG (SQLite FTS5 + NumPy Float32 Vectors + Qwen3 Embedding 0.6B).

Design:
  - Chunks local Markdown, text, TeX, JSON, CSV, and PDFs (via Poppler `pdftotext`) inside `knowledge/`
    with exact line-range citations and SHA-256 incremental indexing.
  - Stores compact binary `float32` vectors directly in SQLite (`BLOB`) and runs vectorized NumPy
    cosine similarity (`matrix @ query_vec`) combined with SQLite FTS5 BM25 lexical scoring.
  - Falls back cleanly to pure-Python vector cosine or offline FTS5 if NumPy or Ollama embeddings
    are not currently available.
"""
from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import struct
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from core.model_router import ModelRouter
from core.telemetry import project_root, utc_now
from mcp_hub.servers.common import find_binary

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional pure-Python fallback
    np = None

TEXT_EXTS = {".md", ".txt", ".tex", ".json", ".csv"}
PDF_EXTS = {".pdf"}
INDEXABLE_EXTS = TEXT_EXTS | PDF_EXTS
MAX_FILE_BYTES = 25 * 1024 * 1024

EmbedFn = Callable[[list[str]], list[list[float]]]


def pack_vector(vec: list[float]) -> bytes:
    if np is not None:
        arr = np.asarray(vec, dtype=np.float32)
        return arr.tobytes()
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def unpack_vector(blob: bytes) -> list[float]:
    if np is not None:
        return np.frombuffer(blob, dtype=np.float32).tolist()
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def batch_cosine_scores(query_vec: list[float], blobs: list[bytes]) -> list[float]:
    """Compute cosine similarities against all chunk vectors (vectorized NumPy when installed)."""
    if not blobs or not query_vec:
        return []
    dim = len(query_vec)
    if np is not None:
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return [0.0] * len(blobs)
        q_unit = q / q_norm
        rows = []
        valid_mask = []
        for b in blobs:
            arr = np.frombuffer(b, dtype=np.float32)
            if arr.shape[0] == dim:
                rows.append(arr)
                valid_mask.append(True)
            else:
                rows.append(np.zeros(dim, dtype=np.float32))
                valid_mask.append(False)
        mat = np.vstack(rows)
        norms = np.linalg.norm(mat, axis=1)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        sims = (mat @ q_unit) / safe_norms
        return [float(s) if ok and norm > 0.0 else 0.0 for s, ok, norm in zip(sims, valid_mask, norms)]

    # Pure-Python fallback
    q_norm = math.sqrt(math.fsum(x * x for x in query_vec))
    if q_norm == 0.0:
        return [0.0] * len(blobs)
    scores: list[float] = []
    for b in blobs:
        v = unpack_vector(b)
        if len(v) != dim:
            scores.append(0.0)
            continue
        v_norm = math.sqrt(math.fsum(x * x for x in v))
        if v_norm == 0.0:
            scores.append(0.0)
            continue
        scores.append(math.fsum(a * b_val for a, b_val in zip(query_vec, v)) / (q_norm * v_norm))
    return scores


def chunk_lines(text: str, max_chars: int = 1200, overlap_lines: int = 2) -> list[dict[str, Any]]:
    lines = text.splitlines()
    if not lines:
        return []
    chunks: list[dict[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n:
        start = i
        buf: list[str] = []
        size = 0
        while i < n:
            line = lines[i]
            if buf and size + len(line) + 1 > max_chars:
                break
            buf.append(line)
            size += len(line) + 1
            i += 1
        body = "\n".join(buf).strip()
        if body:
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "start_line": start + 1,
                    "end_line": i,
                    "text": body,
                }
            )
        if i >= n:
            break
        i = max(start + 1, i - overlap_lines)
    return chunks


def extract_document_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in TEXT_EXTS:
        raw = path.read_bytes()[: 2 * 1024 * 1024]
        return raw.decode("utf-8", errors="replace")
    if ext in PDF_EXTS:
        pdftotext = find_binary("pdftotext")
        if not pdftotext:
            raise RuntimeError("Poppler `pdftotext` is required to index PDFs.")
        proc = subprocess.run([pdftotext, "-layout", str(path), "-"], capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"pdftotext failed on {path.name}: {proc.stderr.strip()[:250]}")
        return proc.stdout
    raise ValueError(f"Unsupported extension: {ext}")


class SemanticMemory:
    """SQLite FTS5 + NumPy Float32 Vector RAG engine over `knowledge/` and explicit memory items."""

    def __init__(
        self,
        db_path: Path | None = None,
        knowledge_dir: Path | None = None,
        router: ModelRouter | None = None,
        embed_fn: EmbedFn | None = None,
    ):
        self.db_path = db_path or (project_root() / "memory" / "semantic.db")
        self.knowledge_dir = knowledge_dir or (project_root() / "knowledge")
        self._router = router
        self._embed_fn = embed_fn
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        sha256 TEXT NOT NULL,
                        byte_size INTEGER NOT NULL,
                        chunk_count INTEGER NOT NULL,
                        embed_model TEXT,
                        indexed_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        text TEXT NOT NULL,
                        embedding_dim INTEGER,
                        embedding_blob BLOB,
                        FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                    );

                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        text,
                        doc_id UNINDEXED,
                        chunk_id UNINDEXED,
                        tokenize='porter unicode61'
                    );
                    """
                )

    def _embed_texts(self, texts: list[str]) -> tuple[list[list[float]] | None, str | None]:
        if not texts:
            return [], None
        if self._embed_fn is not None:
            try:
                vecs = self._embed_fn(texts)
                return vecs, "custom-embed"
            except Exception:
                return None, None
        try:
            router = self._router or ModelRouter()
            decision, vecs = router.embed(texts)
            return vecs, decision.selected_model
        except Exception:
            return None, None

    def discover_files(self) -> list[Path]:
        if not self.knowledge_dir.exists():
            return []
        root_res = self.knowledge_dir.resolve()
        files: list[Path] = []
        for p in sorted(self.knowledge_dir.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.suffix.lower() not in INDEXABLE_EXTS:
                continue
            if not p.resolve().is_relative_to(root_res):
                continue
            if p.stat().st_size <= MAX_FILE_BYTES:
                files.append(p)
        return files

    def ingest_directory(self, *, use_embeddings: bool = True, force: bool = False) -> dict[str, Any]:
        files = self.discover_files()
        root_res = self.knowledge_dir.resolve()
        current_ids = {f"knowledge/{p.resolve().relative_to(root_res).as_posix()}" for p in files}

        indexed = 0
        skipped = 0
        removed = 0
        embedded_chunks = 0
        errors: list[str] = []

        with closing(self._connect()) as conn:
            existing = {r["doc_id"]: r["sha256"] for r in conn.execute("SELECT doc_id, sha256 FROM documents")}
            with conn:
                for old_id in set(existing) - current_ids:
                    if old_id.startswith("knowledge/"):
                        conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (old_id,))
                        conn.execute("DELETE FROM documents WHERE doc_id = ?", (old_id,))
                        removed += 1

            for path in files:
                rel = path.resolve().relative_to(root_res).as_posix()
                doc_id = f"knowledge/{rel}"
                raw_bytes = path.read_bytes()
                digest = hashlib.sha256(raw_bytes).hexdigest()
                if not force and existing.get(doc_id) == digest:
                    skipped += 1
                    continue
                try:
                    text = extract_document_text(path)
                    chunks = chunk_lines(text)
                    vecs, embed_model = self._embed_texts([c["text"] for c in chunks]) if (use_embeddings and chunks) else (None, None)
                    with conn:
                        conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
                        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO documents
                            (doc_id, sha256, byte_size, chunk_count, embed_model, indexed_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (doc_id, digest, len(raw_bytes), len(chunks), embed_model, utc_now()),
                        )
                        for idx, ch in enumerate(chunks):
                            blob = pack_vector(vecs[idx]) if (vecs and idx < len(vecs)) else None
                            dim = len(vecs[idx]) if (vecs and idx < len(vecs)) else None
                            if blob is not None:
                                embedded_chunks += 1
                            cur = conn.execute(
                                """
                                INSERT INTO chunks (doc_id, chunk_index, start_line, end_line, text, embedding_dim, embedding_blob)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                                """,
                                (doc_id, ch["chunk_index"], ch["start_line"], ch["end_line"], ch["text"], dim, blob),
                            )
                            conn.execute(
                                "INSERT INTO chunks_fts (text, doc_id, chunk_id) VALUES (?, ?, ?)",
                                (ch["text"], doc_id, str(cur.lastrowid)),
                            )
                    indexed += 1
                except Exception as exc:
                    errors.append(f"{doc_id}: {exc}")

            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

        return {
            "indexed_documents": indexed,
            "skipped_unchanged": skipped,
            "removed_documents": removed,
            "total_files": len(files),
            "total_chunks": total_chunks,
            "embedded_chunks": embedded_chunks,
            "numpy_accelerated": np is not None,
            "errors": errors,
        }

    def add_text(self, doc_id: str, text: str, *, use_embeddings: bool = True) -> dict[str, Any]:
        """Directly index an in-memory note or snippet under a custom doc_id (e.g. 'memory/note-1')."""
        if not doc_id.strip() or not text.strip():
            raise ValueError("doc_id and text must be non-empty.")
        chunks = chunk_lines(text)
        vecs, embed_model = self._embed_texts([c["text"] for c in chunks]) if (use_embeddings and chunks) else (None, None)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO documents (doc_id, sha256, byte_size, chunk_count, embed_model, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, digest, len(text.encode("utf-8")), len(chunks), embed_model, utc_now()),
                )
                for idx, ch in enumerate(chunks):
                    blob = pack_vector(vecs[idx]) if (vecs and idx < len(vecs)) else None
                    dim = len(vecs[idx]) if (vecs and idx < len(vecs)) else None
                    cur = conn.execute(
                        """
                        INSERT INTO chunks (doc_id, chunk_index, start_line, end_line, text, embedding_dim, embedding_blob)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (doc_id, ch["chunk_index"], ch["start_line"], ch["end_line"], ch["text"], dim, blob),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts (text, doc_id, chunk_id) VALUES (?, ?, ?)",
                        (ch["text"], doc_id, str(cur.lastrowid)),
                    )
        return {"doc_id": doc_id, "chunks": len(chunks), "embed_model": embed_model}

    @staticmethod
    def _fts_query(query: str) -> str:
        tokens = re.findall(r"[A-Za-z0-9_]+", query)
        return " OR ".join(f'"{t}"' for t in tokens[:16])

    def search(self, query: str, *, limit: int = 6, use_embeddings: bool = True) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Search query must be non-empty.")
        limit = max(1, min(int(limit), 25))

        with closing(self._connect()) as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

        if total == 0 and self.discover_files():
            self.ingest_directory(use_embeddings=use_embeddings)

        bm25_scores: dict[int, float] = {}
        vec_scores: dict[int, float] = {}

        with closing(self._connect()) as conn:
            fts_q = self._fts_query(query)
            if fts_q:
                rows = conn.execute(
                    """
                    SELECT CAST(chunk_id AS INTEGER) AS cid, bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT 40
                    """,
                    (fts_q,),
                ).fetchall()
                for idx, row in enumerate(rows):
                    bm25_scores[int(row["cid"])] = 1.0 / (1.0 + 0.15 * idx)

            if use_embeddings:
                vec_rows = conn.execute(
                    "SELECT id, embedding_blob FROM chunks WHERE embedding_blob IS NOT NULL"
                ).fetchall()
                if vec_rows:
                    q_vecs, _ = self._embed_texts([query])
                    if q_vecs and q_vecs[0]:
                        sims = batch_cosine_scores(q_vecs[0], [r["embedding_blob"] for r in vec_rows])
                        for row, sim in zip(vec_rows, sims):
                            if sim > 0.0:
                                vec_scores[int(row["id"])] = sim

            if not bm25_scores and not vec_scores:
                q_low = query.casefold()
                for row in conn.execute("SELECT id, text FROM chunks"):
                    if q_low in row["text"].casefold():
                        bm25_scores[int(row["id"])] = 0.5

            candidate_ids = set(bm25_scores) | set(vec_scores)
            if not candidate_ids:
                return []

            ranked: list[tuple[float, int]] = []
            for cid in candidate_ids:
                b = bm25_scores.get(cid, 0.0)
                v = vec_scores.get(cid, 0.0)
                score = (0.45 * b + 0.55 * v) if (bm25_scores and vec_scores) else (v if vec_scores else b)
                ranked.append((score, cid))
            ranked.sort(key=lambda pair: pair[0], reverse=True)

            mode = "hybrid" if (bm25_scores and vec_scores) else ("vector" if vec_scores else "fts5")
            out: list[dict[str, Any]] = []
            for score, cid in ranked[:limit]:
                row = conn.execute(
                    "SELECT doc_id, start_line, end_line, text FROM chunks WHERE id = ?", (cid,)
                ).fetchone()
                if row:
                    out.append(
                        {
                            "doc_id": row["doc_id"],
                            "start_line": int(row["start_line"]),
                            "end_line": int(row["end_line"]),
                            "score": round(score, 4),
                            "mode": mode,
                            "excerpt": row["text"][:1500],
                        }
                    )
            return out

    def stats(self) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            docs = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            embedded = int(conn.execute("SELECT COUNT(*) FROM chunks WHERE embedding_blob IS NOT NULL").fetchone()[0])
            doc_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT doc_id, chunk_count, embed_model, indexed_at FROM documents ORDER BY doc_id"
                )
            ]
        return {
            "documents": docs,
            "chunks": chunks,
            "embedded_chunks": embedded,
            "numpy_accelerated": np is not None,
            "files_in_knowledge": len(self.discover_files()),
            "indexed_list": doc_rows,
        }
