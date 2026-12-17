from rag_ocr.models import PageText
from rag_ocr.indexing import chunk_pages


DOC_ID = "a" * 64


def test_chunks_preserve_page_provenance_and_limit():
    pages = [
        PageText(1, "alpha " * 120),
        PageText(2, "beta " * 120),
    ]
    chunks = chunk_pages(DOC_ID, "source.pdf", pages, chunk_size=100, overlap=20)

    assert len(chunks) > 2
    assert {chunk.page_number for chunk in chunks} == {1, 2}
    assert all(chunk.document_id == DOC_ID for chunk in chunks)
    assert all(chunk.filename == "source.pdf" for chunk in chunks)
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert all(chunk.chunk_id.endswith(f"_{chunk.page_number}_{chunk.chunk_index}") for chunk in chunks)


def test_chunking_does_not_merge_adjacent_pages():
    chunks = chunk_pages("b" * 64, "two.pdf", [PageText(1, "first"), PageText(2, "second")])
    assert [chunk.text for chunk in chunks] == ["first", "second"]
    assert [chunk.page_number for chunk in chunks] == [1, 2]


def test_section_heading_stays_with_its_checklist_items():
    page = PageText(1, """• Before arrival

Clean the assigned work area

Provide office supplies

• First day

Welcome the employee

Introduce the employee to colleagues""")

    chunks = chunk_pages(DOC_ID, "orientation.pdf", [page], chunk_size=500)

    before, first_day = chunks
    assert before.text.startswith("• Before arrival")
    assert "Clean the assigned work area" in before.text
    assert "Provide office supplies" in before.text
    assert "First day" not in before.text
    assert first_day.text.startswith("• First day")
    assert "Welcome the employee" in first_day.text
    assert "Introduce the employee to colleagues" in first_day.text


def test_heading_starts_new_section_without_a_blank_line():
    page = PageText(1, """• Before arrival

Prepare the workspace
• First day

Welcome the employee""")

    chunks = chunk_pages(DOC_ID, "orientation.pdf", [page])

    assert len(chunks) == 2
    assert chunks[0].text.startswith("• Before arrival")
    assert "First day" not in chunks[0].text
    assert chunks[1].text.startswith("• First day")
    assert "Welcome the employee" in chunks[1].text


def test_checklist_items_are_kept_whole_at_semantic_boundaries():
    first_item = "Confirm the employee has completed the required safety orientation."
    second_item = "Provide the employee with the complete department directory and contact list."
    page = PageText(1, f"• First week\n\n{first_item}\n\n{second_item}")

    chunks = chunk_pages(DOC_ID, "orientation.pdf", [page], chunk_size=110, overlap=20)

    assert sum(first_item in chunk.text for chunk in chunks) == 1
    assert sum(second_item in chunk.text for chunk in chunks) == 1
    assert all(chunk.text.startswith("• First week") for chunk in chunks)


def test_wrapped_checklist_item_stays_together_across_extracted_line_breaks():
    item_start = "Give the employee a tour of the work area including rest rooms"
    item_end = "kitchen areas, fax machine, printers, and other shared equipment."
    page = PageText(1, f"• First day\n\n{item_start}\n\n{item_end}\n\nExplain the access-card process")

    chunks = chunk_pages(DOC_ID, "orientation.pdf", [page], chunk_size=500)

    combined = [chunk for chunk in chunks if item_start in chunk.text or item_end in chunk.text]
    assert len(combined) == 1
    assert item_start in combined[0].text
    assert item_end in combined[0].text
    assert "Explain the access-card process" in combined[0].text


def test_long_section_splits_between_items_and_repeats_heading():
    heading = "• First week"
    items = [(f"Discuss requirement {index}: " + ("important detail " * 7)).strip() for index in range(1, 6)]
    page = PageText(2, heading + "\n\n" + "\n\n".join(items))

    chunks = chunk_pages(DOC_ID, "orientation.pdf", [page], chunk_size=180, overlap=30)

    assert len(chunks) > 1
    assert all(chunk.text.startswith(heading) for chunk in chunks)
    assert all(len(chunk.text) <= 180 for chunk in chunks)
    for item in items:
        assert sum(item in chunk.text for chunk in chunks) == 1


def test_section_chunks_keep_page_and_document_provenance():
    pages = [
        PageText(1, "• Before arrival\n\nPrepare the workspace"),
        PageText(2, "• First week\n\nDiscuss department goals"),
    ]

    chunks = chunk_pages(DOC_ID, "orientation.pdf", pages)

    assert [(chunk.page_number, chunk.document_id, chunk.filename) for chunk in chunks] == [
        (1, DOC_ID, "orientation.pdf"),
        (2, DOC_ID, "orientation.pdf"),
    ]


def test_continuation_on_next_page_repeats_active_heading_and_keeps_provenance():
    pages = [
        PageText(1, "• First day\n\nWelcome the employee"),
        PageText(2, "Introduce the employee to the team"),
    ]

    chunks = chunk_pages(DOC_ID, "orientation.pdf", pages)

    assert chunks[1].page_number == 2
    assert chunks[1].text.startswith("• First day")
    assert "Introduce the employee to the team" in chunks[1].text


def test_related_orientation_sections_never_share_a_chunk():
    page = PageText(1, """• Before arrival

Prepare the workspace

• First day

Welcome the employee

• First week

Discuss the department mission

• First month

Set goals with the employee""")

    chunks = chunk_pages(DOC_ID, "orientation.pdf", [page])
    expected = ["• Before arrival", "• First day", "• First week", "• First month"]

    assert len(chunks) == len(expected)
    for chunk, heading in zip(chunks, expected):
        assert chunk.text.startswith(heading)
        assert sum(other in chunk.text for other in expected) == 1