"""Small domain types shared by the application layers."""

from dataclasses import dataclass
from typing import Literal

DocumentStatus = Literal["UPLOADED", "PROCESSING", "INDEXED", "FAILED"]


@dataclass(frozen=True)
class PdfSource:
    path: str
    filename: str
    size_bytes: int
    sha256: str
    page_count: int


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str
    extraction_method: Literal["EMBEDDED"] = "EMBEDDED"


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    page_end: int | None = None
    section_title: str | None = None
    token_count: int = 0

    @property
    def page_start(self) -> int:
        return self.page_number

