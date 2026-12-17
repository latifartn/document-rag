from pathlib import Path
from dataclasses import replace

import pytest

from rag_ocr.errors import ValidationError
from rag_ocr.validation import validate_pdf


def test_valid_pdf_is_hashed_and_counted(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    pdf_factory(inbox / "sample.pdf", ["First page", "Second page"])

    source = validate_pdf("sample.pdf", config)

    assert source.filename == "sample.pdf"
    assert len(source.sha256) == 64
    assert source.page_count == 2
    assert source.size_bytes > 0


@pytest.mark.parametrize("relative", ["../outside.pdf", "/etc/passwd", "", "a/../../x.pdf"])
def test_rejects_paths_outside_inbox(app_dirs, relative):
    with pytest.raises((ValidationError, FileNotFoundError)):
        validate_pdf(relative, app_dirs[2])


def test_rejects_non_pdf_signature(app_dirs):
    inbox, _, config = app_dirs
    (inbox / "fake.pdf").write_bytes(b"not a pdf")
    with pytest.raises(ValidationError, match="signature"):
        validate_pdf("fake.pdf", config)


def test_rejects_pdf_over_size_limit(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    path = inbox / "large.pdf"
    pdf_factory(path, ["content"])
    with path.open("ab") as pdf_file:
        pdf_file.write(b"0" * (1024 * 1024 + 1))
    limited = replace(config, pdf_max_size_mb=1)
    with pytest.raises(ValidationError, match="size"):
        validate_pdf("large.pdf", limited)


def test_rejects_pdf_over_page_limit(app_dirs, pdf_factory):
    inbox, _, config = app_dirs
    pdf_factory(inbox / "many.pdf", ["one", "two"])
    limited = replace(config, pdf_max_pages=1)
    with pytest.raises(ValidationError, match="page count"):
        validate_pdf("many.pdf", limited)
