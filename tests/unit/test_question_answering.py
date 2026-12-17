from dataclasses import replace

from rag_ocr.config import settings
from rag_ocr.models import PageText, PdfSource
from rag_ocr.retrieval_qa import QuestionService
from rag_ocr.db import RetrievedChunk
from rag_ocr.storage import FilesystemStore


class FakeEmbedder:
    def embed(self, texts):
        assert len(texts) == 1
        return [[0.25, 0.75]]


class FakeRepository:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def search(self, embedding, query_text, top_k, strategy=None):
        self.calls.append((embedding, query_text, top_k, strategy))
        return self.chunks


class FakeGenerator:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, question, chunks):
        self.calls.append((question, chunks))
        return self.response


def indexed_store(app_dirs, document_id):
    _, _, config = app_dirs
    config.documents_data.mkdir(parents=True, exist_ok=True)
    store = FilesystemStore(config)
    source_path = config.documents_inbox / "source.pdf"
    source_path.write_bytes(b"source")
    source = PdfSource(str(source_path), "source.pdf", 6, document_id, 1)
    store.create(source)
    store.save_pages(document_id, [PageText(1, "The pressure is 12 bar.")])
    store.set_status(document_id, "INDEXED")
    return store, config


def test_returns_programmatic_filename_and_page_citation(app_dirs):
    doc_id = "a" * 64
    store, config = indexed_store(app_dirs, doc_id)
    chunk = RetrievedChunk("chunk-1", doc_id, "source.pdf", 1, 1, "The pressure is 12 bar.", 0.2)
    generator = FakeGenerator({"answer": "The pressure is 12 bar.", "evidence_chunk_ids": ["chunk-1", "fake-id"]})
    service = QuestionService(config, store, FakeEmbedder(), FakeRepository([chunk]), generator)

    result = service.ask("What is the pressure?")

    assert result["answer"] == "The pressure is 12 bar."
    assert result["refused"] is False
    assert result["citations"] == [{"document_id": doc_id, "filename": "source.pdf", "page_number": 1}]
    assert result["threshold_is_provisional"] is True
    assert result["retrieval_threshold"] == 0.70
    assert result["retrieval_strategy"] == "hybrid"
    assert result["vector_threshold_applied"] is False


def test_refuses_when_distance_exceeds_provisional_cutoff(app_dirs):
    store, config = indexed_store(app_dirs, "b" * 64)
    chunk = RetrievedChunk("chunk-1", "b" * 64, "source.pdf", 1, 1, "Some text", 0.71)
    generator = FakeGenerator({"answer": "should not be called", "evidence_chunk_ids": ["chunk-1"]})
    config = replace(config, retrieval_strategy="vector")
    service = QuestionService(config, store, FakeEmbedder(), FakeRepository([chunk]), generator)

    result = service.ask("Unrelated question")

    assert result["refused"] is True
    assert result["citations"] == []
    assert generator.calls == []


def test_ignores_chunks_from_non_indexed_documents(app_dirs):
    doc_id = "c" * 64
    store, config = indexed_store(app_dirs, doc_id)
    store.set_status(doc_id, "FAILED", error="test")
    chunk = RetrievedChunk("chunk-1", doc_id, "source.pdf", 1, 1, "Some text", 0.1)
    generator = FakeGenerator({"answer": "should not be called", "evidence_chunk_ids": ["chunk-1"]})
    service = QuestionService(config, store, FakeEmbedder(), FakeRepository([chunk]), generator)

    result = service.ask("Question")

    assert result["refused"] is True
    assert generator.calls == []


def test_refuses_if_generator_returns_no_valid_evidence_ids(app_dirs):
    store, config = indexed_store(app_dirs, "d" * 64)
    chunk = RetrievedChunk("chunk-1", "d" * 64, "source.pdf", 1, 1, "Some text", 0.1)
    generator = FakeGenerator({"answer": "Unsupported answer", "evidence_chunk_ids": ["invented"]})
    service = QuestionService(config, store, FakeEmbedder(), FakeRepository([chunk]), generator)

    result = service.ask("Question")

    assert result["refused"] is True
    assert result["citations"] == []


def test_rejects_blank_question(app_dirs):
    _, _, config = app_dirs
    service = QuestionService(config, store=object(), embedder=object(), repository=object(), generator=object())
    try:
        service.ask("  ")
    except ValueError as exc:
        assert "question" in str(exc)
    else:
        raise AssertionError("blank question was accepted")
