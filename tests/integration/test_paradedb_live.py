"""Live ParadeDB checks; opt in with PARADEDB_TEST_DATABASE_URL."""

import os
import uuid
from dataclasses import replace

import pytest

from rag_ocr.config import settings
from rag_ocr.models import PdfSource, TextChunk
from rag_ocr.db import ParadeDBRepository

pytestmark = pytest.mark.integration


@pytest.fixture
def live_repository():
    dsn = os.getenv("PARADEDB_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set PARADEDB_TEST_DATABASE_URL to run live ParadeDB integration tests.")
    pytest.importorskip("psycopg")
    repository = ParadeDBRepository(replace(settings, database_url=dsn))
    repository.initialize_schema()
    repository.verify_extensions()
    return repository


@pytest.fixture
def indexed_document(live_repository):
    from hashlib import sha256
    doc_id = sha256(uuid.uuid4().bytes).hexdigest()
    source = PdfSource("integration.pdf", "integration.pdf", 1, doc_id, 1)
    chunk_id = f"{doc_id}_1_1"
    chunk = TextChunk(chunk_id, doc_id, source.filename, 1, 1,
                      "Controller alarm E-42 requires a pressure reset.",
                      page_end=1, section_title="Alarm codes", token_count=8)
    live_repository.begin_document(source, f"integration/{doc_id}")
    live_repository.replace_document_chunks([chunk], [[1.0] + [0.0] * 1023])
    live_repository.set_document_status(doc_id, "INDEXED")
    try:
        yield doc_id, chunk_id
    finally:
        with live_repository._connect(live_repository.config.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE document_id = %s", (doc_id,))


def test_live_vector_and_bm25_retrieval(live_repository, indexed_document):
    doc_id, chunk_id = indexed_document
    vector = live_repository.vector_search([1.0] + [0.0] * 1023, 5, document_id=doc_id)
    lexical = live_repository.bm25_search("E-42", 5, document_id=doc_id)
    assert vector and vector[0].chunk_id == chunk_id and vector[0].distance == pytest.approx(0.0)
    assert lexical and lexical[0].chunk_id == chunk_id and lexical[0].bm25_score > 0
    assert vector[0].page_number == lexical[0].page_number == 1


def test_live_hybrid_deduplicates_both_retrieval_channels(live_repository, indexed_document):
    doc_id, chunk_id = indexed_document
    results = live_repository.hybrid_search([1.0] + [0.0] * 1023, "E-42", 5, document_id=doc_id)
    assert len([item for item in results if item.chunk_id == chunk_id]) == 1
    assert results[0].distance is not None and results[0].bm25_score is not None


def test_live_rows_persist_across_independent_connections(live_repository, indexed_document):
    _, chunk_id = indexed_document
    with live_repository._connect(live_repository.config.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT content FROM document_chunks WHERE chunk_id=%s", (chunk_id,))
        row = cur.fetchone()
    assert row and "E-42" in row[0]


def test_live_chunk_write_rolls_back_on_transaction_error(live_repository):
    from hashlib import sha256
    dsn = live_repository.config.postgres_dsn
    doc_id = sha256(uuid.uuid4().bytes).hexdigest()
    with live_repository._connect(dsn) as conn:
        with pytest.raises(RuntimeError, match="rollback fixture"):
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("""INSERT INTO documents
                        (document_id,sha256,original_filename,storage_path,status,page_count)
                        VALUES (%s,%s,'rollback.pdf','integration','PROCESSING',1)""", (doc_id, doc_id))
                    cur.execute("""INSERT INTO document_chunks
                        (chunk_id,document_id,chunk_index,page_start,page_end,content,embedding)
                        VALUES (%s,%s,1,1,1,'rollback',%s::vector)""",
                        (f"{doc_id}_1_1", doc_id, "[" + ",".join(["0"] * 1024) + "]"))
                raise RuntimeError("rollback fixture")
    with live_repository._connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM documents WHERE document_id=%s", (doc_id,))
        assert cur.fetchone()[0] == 0
