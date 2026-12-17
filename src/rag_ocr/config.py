"""Environment-backed application configuration."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


@dataclass(frozen=True)
class Settings:
    documents_inbox: Path = Path(os.getenv("DOCUMENTS_INBOX", "documents"))
    documents_data: Path = Path(os.getenv("DOCUMENTS_DATA", "data/documents"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    embedding_model_id: str = os.getenv("EMBEDDING_MODEL_ID", "qwen3-embedding:0.6b")
    generation_model_id: str = os.getenv("GENERATION_MODEL_ID", "qwen2.5:3b")
    pdf_max_size_mb: int = _int_env("PDF_MAX_SIZE_MB", 20)
    pdf_max_pages: int = _int_env("PDF_MAX_PAGES", 20)
    chunk_size: int = _int_env("CHUNK_SIZE", 500)
    chunk_overlap: int = _int_env("CHUNK_OVERLAP", 100)
    retrieval_top_k: int = _int_env("RETRIEVAL_TOP_K", 5)
    max_cosine_distance: float = _float_env("VECTOR_DISTANCE_THRESHOLD", _float_env("MAX_COSINE_DISTANCE", 0.70))
    retrieval_strategy: str = os.getenv("RETRIEVAL_STRATEGY", "hybrid").lower()
    rrf_k: int = _int_env("RRF_K", 60)
    database_url: str = os.getenv("DATABASE_URL", "")
    database_host: str = os.getenv("DATABASE_HOST", "localhost")
    database_port: int = _int_env("DATABASE_PORT", 5432)
    database_name: str = os.getenv("DATABASE_NAME", "document_rag")
    database_user: str = os.getenv("DATABASE_USER", "document_rag")
    database_password: str = os.getenv("DATABASE_PASSWORD", "")
    def __post_init__(self) -> None:
        if self.pdf_max_size_mb < 1 or self.pdf_max_pages < 1:
            raise ValueError("PDF size and page limits must be positive.")
        if self.chunk_size < 1 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require CHUNK_SIZE > CHUNK_OVERLAP >= 0.")
        if self.retrieval_top_k < 1:
            raise ValueError("RETRIEVAL_TOP_K must be positive.")
        if not 0 <= self.max_cosine_distance <= 2:
            raise ValueError("VECTOR_DISTANCE_THRESHOLD must be between 0 and 2 for cosine distance.")
        if self.retrieval_strategy not in {"vector", "bm25", "hybrid"}:
            raise ValueError("RETRIEVAL_STRATEGY must be vector, bm25, or hybrid.")
        if self.rrf_k < 1:
            raise ValueError("RRF_K must be positive.")
        if not 1 <= self.database_port <= 65535:
            raise ValueError("DATABASE_PORT must be between 1 and 65535.")

    @property
    def postgres_dsn(self) -> str:
        if self.database_url:
            return self.database_url
        from urllib.parse import quote
        return (f"postgresql://{quote(self.database_user, safe='')}:{quote(self.database_password, safe='')}"
                f"@{self.database_host}:{self.database_port}/{quote(self.database_name, safe='')}")

    @property
    def vector_distance_threshold(self) -> float:
        """Backward-compatible name; pgvector `<=>` returns cosine distance."""
        return self.max_cosine_distance

    @property
    def pdf_max_size_bytes(self) -> int:
        return self.pdf_max_size_mb * 1024 * 1024


settings = Settings()
