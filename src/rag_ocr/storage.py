"""Filesystem persistence for originals, page text, and document metadata."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

from rag_ocr.config import Settings, settings
from rag_ocr.errors import StorageError
from rag_ocr.models import DocumentStatus, PageText, PdfSource


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FilesystemStore:
    def __init__(self, config: Settings = settings):
        self.root = config.documents_data

    def document_dir(self, document_id: str) -> Path:
        if len(document_id) != 64 or any(c not in "0123456789abcdef" for c in document_id):
            raise StorageError("Invalid document identifier.")
        return self.root / document_id

    def exists(self, document_id: str) -> bool:
        return (self.document_dir(document_id) / "meta.json").is_file()

    def load_metadata(self, document_id: str) -> dict:
        path = self.document_dir(document_id) / "meta.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise StorageError("Document metadata was not found.") from None
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(f"Could not read document metadata: {exc}") from None

    def find_by_sha256(self, sha256: str) -> dict | None:
        if not self.root.exists():
            return None
        for meta_path in self.root.glob("*/meta.json"):
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if metadata.get("sha256") == sha256 and metadata.get("status") == "INDEXED":
                return metadata
        return None

    def create(self, source: PdfSource) -> dict:
        document_id = source.sha256
        destination = self.document_dir(document_id)
        destination.mkdir(parents=True, exist_ok=False)
        metadata = {
            "document_id": document_id,
            "filename": source.filename,
            "sha256": source.sha256,
            "size_bytes": source.size_bytes,
            "page_count": source.page_count,
            "status": "UPLOADED",
            "error": None,
            "created_at": _now(),
            "updated_at": _now(),
            "pages": [],
        }
        try:
            (destination / "pages").mkdir()
            shutil.copyfile(source.path, destination / "original.pdf")
            self._write_metadata(destination, metadata)
            return metadata
        except Exception as exc:
            shutil.rmtree(destination, ignore_errors=True)
            raise StorageError(f"Could not persist the original PDF: {exc}") from None

    def start_processing(self, source: PdfSource) -> dict:
        """Create a document record or reset a non-indexed attempt for retry."""
        document_id = source.sha256
        if not self.exists(document_id):
            metadata = self.create(source)
        else:
            metadata = self.load_metadata(document_id)
            if metadata.get("status") == "INDEXED":
                return metadata
            directory = self.document_dir(document_id)
            try:
                shutil.copyfile(source.path, directory / "original.pdf")
                pages_dir = directory / "pages"
                shutil.rmtree(pages_dir, ignore_errors=True)
                pages_dir.mkdir(parents=True, exist_ok=True)
                metadata.update({
                    "filename": source.filename,
                    "size_bytes": source.size_bytes,
                    "page_count": source.page_count,
                    "pages": [],
                    "error": None,
                    "status": "UPLOADED",
                    "updated_at": _now(),
                })
                self._write_metadata(directory, metadata)
            except Exception as exc:
                raise StorageError(f"Could not restart document processing: {exc}") from None
        return self.set_status(document_id, "PROCESSING")

    def set_status(self, document_id: str, status: DocumentStatus, error: str | None = None) -> dict:
        metadata = self.load_metadata(document_id)
        metadata["status"] = status
        metadata["error"] = error
        metadata["updated_at"] = _now()
        self._write_metadata(self.document_dir(document_id), metadata)
        return metadata

    def save_pages(self, document_id: str, pages: list[PageText]) -> dict:
        directory = self.document_dir(document_id)
        metadata = self.load_metadata(document_id)
        page_records = []
        try:
            for page in pages:
                filename = f"page_{page.page_number:04d}.txt"
                self._atomic_write(directory / "pages" / filename, page.text)
                page_records.append({
                    "page_number": page.page_number,
                    "text_file": f"pages/{filename}",
                    "extraction_method": page.extraction_method,
                })
            metadata["pages"] = page_records
            metadata["updated_at"] = _now()
            self._write_metadata(directory, metadata)
            return metadata
        except Exception as exc:
            raise StorageError(f"Could not persist extracted page text: {exc}") from None

    def get_page(self, document_id: str, page_number: int) -> str:
        metadata = self.load_metadata(document_id)
        if page_number < 1 or page_number > metadata["page_count"]:
            raise StorageError("Page number is outside the document.")
        page_record = next(
            (item for item in metadata.get("pages", []) if item.get("page_number") == page_number),
            None,
        )
        pages_dir = self.document_dir(document_id) / "pages"
        recorded_name = Path(page_record["text_file"]).name if page_record and page_record.get("text_file") else None
        path = pages_dir / recorded_name if recorded_name else None
        if path is None or not path.is_file():
            path = pages_dir / f"page_{page_number:04d}.txt"
        if not path.is_file():
            # Documents written before the page_ prefix was introduced remain readable.
            path = pages_dir / f"{page_number:04d}.txt"
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise StorageError("Extracted page text was not found.") from None

    def _write_metadata(self, directory: Path, metadata: dict) -> None:
        self._atomic_write(directory / "meta.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except OSError as exc:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise StorageError(f"Could not write {path.name}: {exc}") from None
