"""PostgreSQL/ParadeDB persistence and retrieval adapter.

Vector ``distance`` values are pgvector cosine distances (0 is identical, 2
opposite); BM25 scores are ParadeDB relevance scores (higher is better).
Hybrid ordering uses reciprocal-rank fusion, never mixes those raw scales.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from rag_ocr.config import Settings, settings
from rag_ocr.errors import RetrievalError
from rag_ocr.models import PdfSource, TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    distance: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None

    @property
    def page_start(self) -> int:
        return self.page_number

    @property
    def page_end(self) -> int:
        return self.page_number


class ParadeDBRepository:
    def __init__(self, config: Settings = settings, connect: Callable | None = None):
        self.config = config
        if connect is None:
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError("Install psycopg[binary] to use the ParadeDB repository.") from exc
            connect = psycopg.connect
        self._connect = connect

    def initialize_schema(self) -> None:
        sql = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        with self._connect(self.config.postgres_dsn) as conn:
            with conn.cursor() as cur:
                for statement in sql.split(";"):
                    if statement.strip():
                        cur.execute(statement.strip())

    def verify_extensions(self) -> dict[str, str]:
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_search')")
            found = dict(cur.fetchall())
        missing = {"vector", "pg_search"} - found.keys()
        if missing:
            raise RetrievalError(f"Required PostgreSQL extensions are unavailable: {', '.join(sorted(missing))}")
        return found

    def find_document_by_sha256(self, sha256: str) -> dict | None:
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute("""SELECT document_id, original_filename, status FROM documents WHERE sha256 = %s""", (sha256,))
            row = cur.fetchone()
        return None if row is None else {"document_id": row[0], "filename": row[1], "status": row[2]}

    def begin_document(self, source: PdfSource, storage_path: str) -> None:
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute("""INSERT INTO documents
                (document_id, sha256, original_filename, storage_path, status, page_count, error_message, indexed_at)
                VALUES (%s, %s, %s, %s, 'PROCESSING', %s, NULL, NULL)
                ON CONFLICT (document_id) DO UPDATE SET
                    original_filename = EXCLUDED.original_filename,
                    storage_path = EXCLUDED.storage_path,
                    status = 'PROCESSING', page_count = EXCLUDED.page_count,
                    error_message = NULL, indexed_at = NULL
                WHERE documents.status <> 'INDEXED'""",
                (source.sha256, source.sha256, source.filename, storage_path, source.page_count))

    def replace_document_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding.")
        if not chunks:
            return
        document_id = chunks[0].document_id
        if any(chunk.document_id != document_id for chunk in chunks):
            raise ValueError("A chunk batch can contain only one document.")
        invalid_dimension = next((len(embedding) for embedding in embeddings if len(embedding) != 1024), None)
        if invalid_dimension is not None:
            raise ValueError(f"Embedding dimension is {invalid_dimension}; expected 1024.")
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))
            for chunk, embedding in zip(chunks, embeddings):
                vector = "[" + ",".join(str(float(value)) for value in embedding) + "]"
                cur.execute("""INSERT INTO document_chunks
                    (chunk_id, document_id, chunk_index, page_start, page_end, section_title, content, embedding, token_count)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector,%s)""",
                    (chunk.chunk_id, chunk.document_id, chunk.chunk_index, chunk.page_start,
                     chunk.page_end or chunk.page_number, chunk.section_title, chunk.text, vector,
                     chunk.token_count))

    def set_document_status(self, document_id: str, status: str, error: str | None = None) -> None:
        if status not in {"UPLOADED", "PROCESSING", "INDEXED", "FAILED"}:
            raise ValueError(f"Invalid document status: {status}")
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute("""UPDATE documents SET status=%s, error_message=%s,
                indexed_at=CASE WHEN %s='INDEXED' THEN now() ELSE NULL END WHERE document_id=%s""",
                (status, error, status, document_id))

    def delete_document_chunks(self, document_id: str) -> None:
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))

    def vector_search(self, embedding: list[float], top_k: int, document_id: str | None = None) -> list[RetrievedChunk]:
        if len(embedding) != 1024:
            raise ValueError("Query embedding must have 1024 dimensions.")
        vector = "[" + ",".join(str(float(value)) for value in embedding) + "]"
        where_doc = " AND d.document_id = %s" if document_id else ""
        params = [vector, *([document_id] if document_id else []), vector, top_k]
        query = f"""SELECT c.chunk_id,c.document_id,d.original_filename,c.page_start,c.chunk_index,c.content,
            c.embedding <=> %s::vector AS cosine_distance
            FROM document_chunks c JOIN documents d USING(document_id)
            WHERE d.status='INDEXED'{where_doc}
            ORDER BY c.embedding <=> %s::vector LIMIT %s"""
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute(query, params)
            return [RetrievedChunk(row[0], row[1], row[2], row[3], row[4], row[5], distance=float(row[6]))
                    for row in cur.fetchall()]

    def bm25_search(self, query_text: str, top_k: int, document_id: str | None = None) -> list[RetrievedChunk]:
        where_doc = " AND d.document_id = %s" if document_id else ""
        query = f"""SELECT c.chunk_id,c.document_id,d.original_filename,c.page_start,c.chunk_index,c.content,
            pdb.score(c.chunk_id) AS bm25_score
            FROM document_chunks c JOIN documents d USING(document_id)
            WHERE c.content ||| %s AND d.status='INDEXED'{where_doc}
            ORDER BY bm25_score DESC, c.chunk_id LIMIT %s"""
        params = [query_text, *([document_id] if document_id else []), top_k]
        with self._connect(self.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute(query, params)
            return [RetrievedChunk(row[0], row[1], row[2], row[3], row[4], row[5], bm25_score=float(row[6]))
                    for row in cur.fetchall()]

    @staticmethod
    def reciprocal_rank_fusion(vector_results: list[RetrievedChunk], bm25_results: list[RetrievedChunk],
                               limit: int, rrf_k: int = 60) -> list[RetrievedChunk]:
        merged: dict[str, tuple[RetrievedChunk, float]] = {}
        for results in (vector_results, bm25_results):
            channel_seen: set[str] = set()
            rank = 0
            for chunk in results:
                if chunk.chunk_id in channel_seen:
                    continue
                channel_seen.add(chunk.chunk_id)
                rank += 1
                old, score = merged.get(chunk.chunk_id, (chunk, 0.0))
                old = replace(
                    old,
                    distance=old.distance if old.distance is not None else chunk.distance,
                    bm25_score=old.bm25_score if old.bm25_score is not None else chunk.bm25_score,
                )
                merged[chunk.chunk_id] = (old, score + 1.0 / (rrf_k + rank))
        ranked = sorted(merged.values(), key=lambda item: (-item[1], item[0].chunk_id))
        return [replace(chunk, rrf_score=score) for chunk, score in ranked[:limit]]

    def hybrid_search(self, embedding: list[float], query_text: str, top_k: int,
                      document_id: str | None = None) -> list[RetrievedChunk]:
        candidate_limit = max(top_k, top_k * 3)
        vector = self.vector_search(embedding, candidate_limit, document_id)
        lexical = self.bm25_search(query_text, candidate_limit, document_id)
        return self.reciprocal_rank_fusion(vector, lexical, top_k, self.config.rrf_k)

    def search(self, embedding: list[float], query_text: str, top_k: int,
               strategy: str | None = None, document_id: str | None = None) -> list[RetrievedChunk]:
        strategy = strategy or self.config.retrieval_strategy
        if strategy == "vector":
            return self.vector_search(embedding, top_k, document_id)
        if strategy == "bm25":
            return self.bm25_search(query_text, top_k, document_id)
        if strategy == "hybrid":
            return self.hybrid_search(embedding, query_text, top_k, document_id)
        raise ValueError(f"Unsupported retrieval strategy: {strategy}")
