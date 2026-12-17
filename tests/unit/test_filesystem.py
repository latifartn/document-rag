import hashlib

from rag_ocr.models import PageText
from rag_ocr.storage import FilesystemStore
from rag_ocr.validation import validate_pdf


def test_persists_original_metadata_pages_and_status(app_dirs, pdf_factory):
    inbox, data, config = app_dirs
    pdf_path = inbox / "sample.pdf"
    pdf_factory(pdf_path, ["A known sentence."])
    source = validate_pdf("sample.pdf", config)

    store = FilesystemStore(config)
    metadata = store.create(source)
    store.set_status(source.sha256, "PROCESSING")
    store.save_pages(source.sha256, [PageText(1, "A known sentence.")])
    store.set_status(source.sha256, "INDEXED")

    doc_dir = data / source.sha256
    assert (doc_dir / "original.pdf").read_bytes() == pdf_path.read_bytes()
    assert hashlib.sha256((doc_dir / "original.pdf").read_bytes()).hexdigest() == source.sha256
    assert (doc_dir / "pages" / "page_0001.txt").read_text(encoding="utf-8") == "A known sentence."
    assert store.load_metadata(source.sha256)["pages"][0]["text_file"] == "pages/page_0001.txt"
    assert store.get_page(source.sha256, 1) == "A known sentence."
    assert store.load_metadata(source.sha256)["status"] == "INDEXED"
    assert store.find_by_sha256(source.sha256)["document_id"] == metadata["document_id"]
