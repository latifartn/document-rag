from dataclasses import replace
from pathlib import Path
import shutil
import re

import fitz
import pytest

from rag_ocr.config import settings


@pytest.fixture
def app_dirs(request):
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.name)
    runtime = Path(__file__).parent / "_runtime" / safe_name
    shutil.rmtree(runtime, ignore_errors=True)
    runtime.mkdir(parents=True)
    inbox = runtime / "inbox"
    data = runtime / "data"
    inbox.mkdir()
    config = replace(settings, documents_inbox=inbox, documents_data=data)
    yield inbox, data, config
    shutil.rmtree(runtime, ignore_errors=True)


def make_pdf(path: Path, pages: list[str]) -> None:
    pdf = fitz.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()


@pytest.fixture
def pdf_factory():
    return make_pdf
