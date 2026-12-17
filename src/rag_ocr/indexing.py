"""Section-aware, page-preserving text chunking."""

import re

from rag_ocr.models import PageText, TextChunk


_HEADING_BULLET = re.compile(r"^(?:•|▪|◆|■)\s+(.+)$")
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+\S")
_NUMBERED_HEADING = re.compile(r"^(?:(?:section|chapter)\s+)?\d+\.\d+(?:\.\d+)*(?:[.):])?\s+\S", re.IGNORECASE)
_HEADING_STOPWORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}
_ACTION_STARTS = {
    "arrange", "assign", "attend", "clean", "confirm", "continually", "describe",
    "develop", "discuss", "elicit", "encourage", "ensure", "explain", "familiarize",
    "give", "inform", "introduce", "make", "obtain", "order", "provide", "refer",
    "review", "schedule", "set", "welcome", "call", "check", "complete", "create",
    "identify", "list", "maintain", "notify", "submit", "update", "use", "verify",
}


def _is_heading(paragraph: str) -> bool:
    value = paragraph.strip()
    if not value:
        return False
    if _MARKDOWN_HEADING.match(value) or _NUMBERED_HEADING.match(value):
        return True

    bullet = _HEADING_BULLET.match(value)
    if bullet:
        title = bullet.group(1).strip()
        first_word = title.split(maxsplit=1)[0].lower().rstrip(":.,;!?()") if title else ""
        return (
            len(title) <= 120
            and len(title.split()) <= 14
            and title[-1:] not in ".!?;"
            and first_word not in _ACTION_STARTS
        )

    # Also recognize short, standalone title-case labels without a bullet.
    if len(value) <= 120 and len(value.split()) <= 12 and value[-1:] not in ".!?;:":
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", value)
        if len(words) >= 2:
            return all(
                word[0].isupper() or word.lower() in _HEADING_STOPWORDS
                for word in words
            )
    return False


def _starts_heading_line(line: str) -> bool:
    value = line.strip()
    return bool(
        _HEADING_BULLET.match(value)
        or _MARKDOWN_HEADING.match(value)
        or _NUMBERED_HEADING.match(value)
    )


def _starts_item(paragraph: str) -> bool:
    value = re.sub(r"^(?:[-*+•▪◆■]|\d+[.)])\s+", "", paragraph.strip())
    first_word = value.split(maxsplit=1)[0].rstrip(":.,;!?()") if value else ""
    if re.match(r"^(?:requirement|item)\s+\d+", value, re.IGNORECASE):
        return True
    return bool(first_word and first_word[0].isupper() and first_word.lower() in _ACTION_STARTS)


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "?", "!"))


def _paragraphs(text: str) -> list[str]:
    paragraphs: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for line in text.splitlines():
        value = line.strip()
        if not value:
            flush()
            continue
        # PDF extraction sometimes omits a blank line before a section heading.
        if current and _starts_heading_line(value):
            flush()
        current.append(value)
    flush()
    return paragraphs


def _split_long_item(text: str, limit: int, overlap: int) -> list[str]:
    """Split one overlong semantic item at word boundaries, with word overlap."""
    words = text.split()
    parts: list[str] = []
    current: list[str] = []
    for word in words:
        if len(word) > limit:
            if current:
                parts.append(" ".join(current))
                current = []
            # A single unusually long token is the only case where a word must be cut.
            parts.extend(word[index:index + limit] for index in range(0, len(word), limit))
            continue
        candidate = " ".join([*current, word])
        if current and len(candidate) > limit:
            parts.append(" ".join(current))
            if overlap:
                carry: list[str] = []
                carry_length = 0
                for previous in reversed(current):
                    added = len(previous) + (1 if carry else 0)
                    if carry_length + added > overlap:
                        break
                    carry.insert(0, previous)
                    carry_length += added
                current = carry
            else:
                current = []
            if len(" ".join([*current, word])) > limit:
                current = [word]
            else:
                current.append(word)
        else:
            current.append(word)
    if current:
        parts.append(" ".join(current))
    return parts or [text]


def _section_chunks(heading: str | None, items: list[str], chunk_size: int, overlap: int) -> list[str]:
    prefix = f"{heading}\n\n" if heading else ""
    content_limit = chunk_size - len(prefix)
    if content_limit < 1:
        raise ValueError("Section heading must be shorter than chunk_size.")

    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append(prefix + "\n\n".join(current))
            current = []

    for item in items:
        candidate = "\n\n".join([*current, item])
        if len(candidate) <= content_limit:
            current.append(item)
            continue
        flush()
        if len(item) <= content_limit:
            current = [item]
            continue
        for part in _split_long_item(item, content_limit, overlap):
            chunks.append(prefix + part)

    flush()
    return chunks


def chunk_pages(
    document_id: str,
    filename: str,
    pages: list[PageText],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[TextChunk]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    chunks: list[TextChunk] = []
    active_heading: str | None = None
    for page in pages:
        section_heading: str | None = active_heading
        section_items: list[str] = []
        page_chunk_index = 0

        def flush_section() -> None:
            nonlocal page_chunk_index
            values = _section_chunks(section_heading, section_items, chunk_size, overlap)
            for value in values:
                page_chunk_index += 1
                chunks.append(TextChunk(
                    chunk_id=f"{document_id}_{page.page_number}_{page_chunk_index}",
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=page_chunk_index,
                    text=value,
                    page_end=page.page_number,
                    section_title=section_heading,
                    token_count=len(value.split()),
                ))

        current_item = ""
        for paragraph in _paragraphs(page.text):
            if _is_heading(paragraph):
                if current_item:
                    section_items.append(current_item)
                    current_item = ""
                if section_items:
                    flush_section()
                section_heading = paragraph
                active_heading = paragraph
                section_items = []
            elif current_item and (_starts_item(paragraph) or _ends_sentence(current_item)):
                section_items.append(current_item)
                current_item = paragraph
            else:
                current_item = f"{current_item} {paragraph}".strip() if current_item else paragraph

        if current_item:
            section_items.append(current_item)
        if section_items:
            flush_section()
    return chunks
