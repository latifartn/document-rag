"""FastMCP server and registration of the application's two supported tools."""

from fastmcp import FastMCP

from rag_ocr.config import Settings, settings
from rag_ocr.db import ParadeDBRepository
from rag_ocr.ingestion import IngestionService
from rag_ocr.retrieval_qa import QuestionService
from rag_ocr.storage import FilesystemStore


def create_server(ingestion=None, questions=None, config: Settings = settings) -> FastMCP:
    mcp = FastMCP("Document RAG")
    if ingestion is None or questions is None:
        store = FilesystemStore(config)
        repository = ParadeDBRepository(config)
        repository.initialize_schema()
        repository.verify_extensions()
        ingestion = ingestion or IngestionService(config, store=store, repository=repository)
        questions = questions or QuestionService(config, store=store, repository=repository)

    @mcp.tool()
    def ingest_pdf(relative_path: str) -> dict:
        """Ingest one digital PDF staged in the configured documents inbox."""
        return ingestion.ingest_pdf(relative_path)

    @mcp.tool()
    def ask_question(question: str) -> dict:
        """Answer from indexed PDFs with document and page citations."""
        return questions.ask(question)

    return mcp
