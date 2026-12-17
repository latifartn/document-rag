from dataclasses import replace

import pytest

from rag_ocr.config import settings
from rag_ocr.errors import ExtractionError
from rag_ocr.ingestion import IngestionService
from rag_ocr.validation import validate_pdf
from rag_ocr.models import PageText
from rag_ocr.storage import FilesystemStore


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[float(index + 1), 0.5] for index, _ in enumerate(texts)]


class FakeRepository:
    def __init__(self):
        self.records = {}
        self.statuses = {}
        self.deleted = []
        self.documents = {}

    def find_document_by_sha256(self, sha256):
        return self.documents.get(sha256)

    def begin_document(self, source, storage_path):
        self.started = (source.sha256, storage_path)
        self.documents[source.sha256] = {
            "document_id": source.sha256, "filename": source.filename, "status": "PROCESSING"
        }

    def replace_document_chunks(self, chunks, embeddings):
        self.records.update({chunk.chunk_id: (chunk, embedding) for chunk, embedding in zip(chunks, embeddings)})
        self.statuses[chunks[0].document_id] = "PROCESSING"

    def set_document_status(self, document_id, status, error=None):
        self.statuses[document_id] = status
        if document_id in self.documents:
            self.documents[document_id]["status"] = status

    def delete_document_chunks(self, document_id):
        self.deleted.append(document_id)
        self.records = {key: value for key, value in self.records.items() if value[0].document_id != document_id}


def test_ingests_digital_pdf_and_skips_repeat(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    pdf_factory(inbox / "source.pdf", ["The safe operating pressure is 12 bar.", "Inspect every 30 days."])
    store, embedder, repository = FilesystemStore(config), FakeEmbedder(), FakeRepository()
    service = IngestionService(config, store, embedder, repository)

    first = service.ingest_pdf("source.pdf")
    second = service.ingest_pdf("source.pdf")

    assert first["result"] == "INGESTED"
    assert first["status"] == "INDEXED"
    assert first["page_count"] == 2
    assert first["chunk_count"] == 2
    assert second["result"] == "SKIPPED_DUPLICATE"
    assert len(embedder.calls) == 1
    metadata = store.load_metadata(first["document_id"])
    assert metadata["status"] == "INDEXED"
    assert store.get_page(first["document_id"], 2) == "Inspect every 30 days."
    assert set(repository.statuses.values()) == {"INDEXED"}


def test_reingests_filesystem_indexed_document_when_paradedb_has_no_record(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    pdf_factory(inbox / "source.pdf", ["Legacy indexed source text."])
    source = validate_pdf("source.pdf", config)
    store, repository = FilesystemStore(config), FakeRepository()
    store.start_processing(source)
    store.set_status(source.sha256, "INDEXED")
    service = IngestionService(config, store, FakeEmbedder(), repository)
    result = service.ingest_pdf("source.pdf")
    assert result["result"] == "INGESTED"
    assert repository.statuses[source.sha256] == "INDEXED"


def test_failed_extraction_records_failed_status_and_cleans_vectors(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    pdf_factory(inbox / "source.pdf", ["Digital text."])
    store, repository = FilesystemStore(config), FakeRepository()

    def fail_extraction(_):
        raise ExtractionError("fixture failure")

    service = IngestionService(config, store, FakeEmbedder(), repository, fail_extraction)
    with pytest.raises(ExtractionError, match="fixture failure"):
        service.ingest_pdf("source.pdf")

    metadata = store.load_metadata(next((config.documents_data).iterdir()).name)
    assert metadata["status"] == "FAILED"
    assert metadata["error"] == "fixture failure"
    assert repository.deleted == [metadata["document_id"]]


def test_embedding_failure_marks_database_and_filesystem_failed(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    pdf_factory(inbox / "source.pdf", ["Digital text."])
    store, repository = FilesystemStore(config), FakeRepository()

    class BrokenEmbedder:
        def embed(self, _):
            raise RuntimeError("Ollama unavailable")

    service = IngestionService(config, store, BrokenEmbedder(), repository)
    with pytest.raises(Exception, match="Ollama unavailable"):
        service.ingest_pdf("source.pdf")
    document_id = next(config.documents_data.iterdir()).name
    assert store.load_metadata(document_id)["status"] == "FAILED"
    assert repository.statuses[document_id] == "FAILED"


def test_database_chunk_failure_rolls_back_partial_chunks_and_marks_failed(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    pdf_factory(inbox / "source.pdf", ["Digital text."])
    store, repository = FilesystemStore(config), FakeRepository()

    def fail_insert(chunks, embeddings):
        repository.records["partial"] = (chunks[0], embeddings[0])
        raise RuntimeError("database insertion failed")

    repository.replace_document_chunks = fail_insert
    service = IngestionService(config, store, FakeEmbedder(), repository)
    with pytest.raises(Exception, match="database insertion failed"):
        service.ingest_pdf("source.pdf")
    document_id = next(config.documents_data.iterdir()).name
    assert store.load_metadata(document_id)["status"] == "FAILED"
    assert repository.statuses[document_id] == "FAILED"
    assert repository.deleted == [document_id]
