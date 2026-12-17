from dataclasses import replace

import pytest

from rag_ocr.config import settings
from rag_ocr.models import PdfSource, TextChunk
from rag_ocr.db import ParadeDBRepository, RetrievedChunk


def chunk(name, page=1):
    return RetrievedChunk(name, "doc", "manual.pdf", page, page, name)


def test_rrf_deduplicates_results_and_sorts_deterministically():
    vector = [RetrievedChunk("shared", "doc", "manual.pdf", 1, 1, "shared", distance=0.1), chunk("vector-only")]
    lexical = [RetrievedChunk("shared", "doc", "manual.pdf", 1, 1, "shared", bm25_score=9.0), chunk("lexical-only")]
    ranked = ParadeDBRepository.reciprocal_rank_fusion(vector, lexical, 3, rrf_k=1)
    assert [item.chunk_id for item in ranked] == ["shared", "lexical-only", "vector-only"]
    assert ranked[0].rrf_score == pytest.approx(1.0)
    assert ranked[0].distance == 0.1
    assert ranked[0].bm25_score == 9.0
    assert ranked[0].page_number == 1


def test_rrf_ties_use_chunk_id_for_repeatability():
    ranked = ParadeDBRepository.reciprocal_rank_fusion([chunk("b")], [chunk("a")], 2, rrf_k=60)
    assert [item.chunk_id for item in ranked] == ["a", "b"]


def test_rrf_counts_each_chunk_once_per_retrieval_channel():
    ranked = ParadeDBRepository.reciprocal_rank_fusion(
        [chunk("same"), chunk("same"), chunk("other")], [], 2, rrf_k=10
    )
    assert ranked[0].rrf_score == pytest.approx(1 / 11)
    assert ranked[1].rrf_score == pytest.approx(1 / 12)


def test_connection_and_schema_initialization_are_separate_from_mcp():
    statements = []

    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def execute(self, sql, params=None): statements.append(sql)

    class Connection:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def cursor(self): return Cursor()

    repository = ParadeDBRepository(replace(settings, database_url="postgresql://test"), connect=lambda dsn: Connection())
    repository.initialize_schema()
    assert statements[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert statements[1] == "CREATE EXTENSION IF NOT EXISTS pg_search"
    assert any("VECTOR(1024)" in statement for statement in statements)
    assert any("USING hnsw" in statement for statement in statements)
    assert any("USING paradedb" in statement for statement in statements)


def test_persistence_rejects_bad_embedding_dimensions_before_sql():
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def execute(self, *_): raise AssertionError("SQL should not run")

    class Connection:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def cursor(self): return Cursor()

    repository = ParadeDBRepository(connect=lambda _: Connection())
    item = TextChunk("doc_1_1", "doc", "manual.pdf", 1, 1, "Evidence")
    with pytest.raises(ValueError, match="expected 1024"):
        repository.replace_document_chunks([item], [[0.1, 0.2]])


def test_vector_search_returns_distance_semantics_and_page_metadata():
    seen = {}

    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def execute(self, sql, params): seen.update(sql=sql, params=params)
        def fetchall(self): return [("c1", "doc", "manual.pdf", 7, 2, "evidence", 0.2)]

    class Connection:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def cursor(self): return Cursor()

    repository = ParadeDBRepository(connect=lambda _: Connection())
    records = repository.vector_search([0.0] * 1024, 5, document_id="doc")
    assert records[0].distance == 0.2
    assert records[0].page_number == 7
    assert "<=>" in seen["sql"]
    assert seen["params"][-1] == 5
    assert "doc" in seen["params"]


def test_bm25_search_has_document_filter_and_score_ordering():
    seen = {}

    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def execute(self, sql, params): seen.update(sql=sql, params=params)
        def fetchall(self): return [("c1", "doc", "manual.pdf", 4, 1, "error E-42", 3.8)]

    class Connection:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def cursor(self): return Cursor()

    repository = ParadeDBRepository(connect=lambda _: Connection())
    records = repository.bm25_search("E-42", 5, document_id="doc")
    assert records[0].bm25_score == 3.8
    assert records[0].page_number == 4
    assert "|||" in seen["sql"]
    assert "document_id = %s" in seen["sql"]
