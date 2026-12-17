import pytest

from rag_ocr.errors import ExtractionError
from rag_ocr.normalization import normalize_page_text
from rag_ocr.ingestion import extract_embedded_pages


def test_extracts_text_page_by_page(app_dirs, pdf_factory):
    inbox, _, _ = app_dirs
    pdf_path = inbox / "digital.pdf"
    pdf_factory(pdf_path, ["First page line one.\nFirst page line two.", "Second page text."])

    pages = extract_embedded_pages(str(pdf_path))

    assert [(page.page_number, page.text) for page in pages] == [
        (1, "First page line one.\nFirst page line two."),
        (2, "Second page text."),
    ]
    assert all(page.extraction_method == "EMBEDDED" for page in pages)


def test_rejects_page_without_embedded_text(app_dirs, pdf_factory):
    inbox, _, _ = app_dirs
    pdf_path = inbox / "scanned.pdf"
    pdf_factory(pdf_path, ["Digital page", ""])

    with pytest.raises(ExtractionError, match="Page 2 has no embedded text"):
        extract_embedded_pages(str(pdf_path))


def test_normalization_preserves_paragraphs_and_unicode():
    assert normalize_page_text("  Riga\r\n\r\n  Ēka\u00a0Nr. 2  \n\n") == "Riga\n\nĒka Nr. 2"
