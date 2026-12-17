"""Validation for PDFs staged in the mounted inbox."""

import hashlib
from pathlib import Path

import pymupdf

from rag_ocr.config import Settings, settings
from rag_ocr.errors import ValidationError
from rag_ocr.models import PdfSource


def validate_pdf(relative_path: str, config: Settings = settings) -> PdfSource:
    if not relative_path or "\x00" in relative_path:
        raise ValidationError("A PDF filename under /documents is required.")

    normalized = relative_path.replace("\\", "/")
    candidate_name = Path(normalized)
    if candidate_name.is_absolute() or any(part in {"..", ""} for part in normalized.split("/")):
        raise ValidationError("The path must stay inside the mounted documents inbox.")

    inbox = config.documents_inbox.resolve()
    candidate = (inbox / candidate_name).resolve(strict=True)
    try:
        candidate.relative_to(inbox)
    except ValueError:
        raise ValidationError("The path must stay inside the mounted documents inbox.") from None

    if not candidate.is_file() or candidate.suffix.lower() != ".pdf":
        raise ValidationError("The selected source must be a PDF file.")

    size_bytes = candidate.stat().st_size
    if size_bytes <= 0 or size_bytes > config.pdf_max_size_bytes:
        raise ValidationError(
            f"PDF size must be between 1 byte and {config.pdf_max_size_mb} MB."
        )

    with candidate.open("rb") as source_file:
        signature = source_file.read(1024)
        if b"%PDF-" not in signature:
            raise ValidationError("The file does not have a valid PDF signature.")
        source_file.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)

    try:
        with pymupdf.open(candidate) as pdf:
            page_count = pdf.page_count
    except Exception as exc:
        raise ValidationError(f"The PDF could not be opened: {exc}") from None

    if page_count < 1 or page_count > config.pdf_max_pages:
        raise ValidationError(f"PDF page count must be between 1 and {config.pdf_max_pages}.")

    return PdfSource(
        path=str(candidate),
        filename=candidate.name,
        size_bytes=size_bytes,
        sha256=digest.hexdigest(),
        page_count=page_count,
    )
