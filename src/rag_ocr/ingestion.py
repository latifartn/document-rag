"""Milestone 1 digital-PDF ingestion orchestration."""

import pymupdf

from rag_ocr.config import Settings, settings
from rag_ocr.errors import DocumentError, ExtractionError
from rag_ocr.models import PageText
from rag_ocr.normalization import normalize_page_text
from rag_ocr.validation import validate_pdf
from rag_ocr.indexing import chunk_pages
from rag_ocr.ollama_client import OllamaEmbedder
from rag_ocr.db import ParadeDBRepository
from rag_ocr.storage import FilesystemStore


def extract_embedded_pages(pdf_path: str) -> list[PageText]:
    """Extract embedded text from digital PDFs; scanned-page OCR is unsupported."""
    pages: list[PageText] = []
    try:
        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = normalize_page_text(page.get_text("text"))
                if not text:
                    raise ExtractionError(
                        f"Page {page_number} has no embedded text. Scanned-page OCR is not implemented."
                    )
                pages.append(PageText(page_number=page_number, text=text))
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not extract embedded PDF text: {exc}") from None
    if not pages:
        raise ExtractionError("The PDF contains no pages.")
    return pages


class IngestionService:
    def __init__(
        self,
        config: Settings = settings,
        store: FilesystemStore | None = None,
        embedder=None,
        repository=None,
        extractor=extract_embedded_pages,
    ):
        self.config = config
        self.store = store or FilesystemStore(config)
        self.embedder = embedder or OllamaEmbedder(config.embedding_model_id, config.ollama_base_url)
        self.repository = repository or ParadeDBRepository(config)
        self.extractor = extractor

    def ingest_pdf(self, relative_path: str) -> dict:
        source = validate_pdf(relative_path, self.config)
        database_duplicate = self.repository.find_document_by_sha256(source.sha256)
        if database_duplicate and database_duplicate["status"] == "INDEXED":
            return {
                "document_id": database_duplicate["document_id"],
                "filename": database_duplicate["filename"],
                "status": "INDEXED",
                "result": "SKIPPED_DUPLICATE",
            }

        document_id = source.sha256
        started = False
        try:
            self.store.start_processing(source)
            started = True
            storage_path = str(self.store.document_dir(document_id))
            self.repository.begin_document(source, storage_path)
            pages = self.extractor(source.path)
            self.store.save_pages(document_id, pages)
            chunks = chunk_pages(
                document_id,
                source.filename,
                pages,
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap,
            )
            if not chunks:
                raise DocumentError("No text chunks were produced from the PDF.")
            embeddings = self.embedder.embed([chunk.text for chunk in chunks])
            self.repository.replace_document_chunks(chunks, embeddings)
            self.repository.set_document_status(document_id, "INDEXED")
            self.store.set_status(document_id, "INDEXED")
            return {
                "document_id": document_id,
                "filename": source.filename,
                "status": "INDEXED",
                "result": "INGESTED",
                "page_count": source.page_count,
                "chunk_count": len(chunks),
            }
        except Exception as exc:
            try:
                self.repository.delete_document_chunks(document_id)
            except Exception:
                pass
            try:
                self.repository.set_document_status(document_id, "FAILED", error=str(exc)[:1000])
            except Exception:
                pass
            if started or self.store.exists(document_id):
                try:
                    self.store.set_status(document_id, "FAILED", error=str(exc)[:1000])
                except Exception:
                    pass
            if isinstance(exc, DocumentError):
                raise
            raise DocumentError(f"PDF ingestion failed: {exc}") from None
