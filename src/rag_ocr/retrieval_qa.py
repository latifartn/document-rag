"""Grounded question answering and programmatic citation construction."""

from rag_ocr.config import Settings, settings
from rag_ocr.ollama_client import OllamaEmbedder
from rag_ocr.ollama_client import OllamaAnswerGenerator
from rag_ocr.db import ParadeDBRepository, RetrievedChunk
from rag_ocr.storage import FilesystemStore


class QuestionService:
    def __init__(
        self,
        config: Settings = settings,
        store: FilesystemStore | None = None,
        embedder=None,
        repository=None,
        generator=None,
    ):
        self.config = config
        self.store = store or FilesystemStore(config)
        self.embedder = embedder or OllamaEmbedder(config.embedding_model_id, config.ollama_base_url)
        self.repository = repository or ParadeDBRepository(config)
        self.generator = generator or OllamaAnswerGenerator(config.generation_model_id, config.ollama_base_url)

    def ask(self, question: str) -> dict:
        question = (question or "").strip()
        if not question:
            raise ValueError("A non-empty question is required.")
        query_embedding = self.embedder.embed([question])[0]
        retrieved = self.repository.search(
            query_embedding, question, self.config.retrieval_top_k, self.config.retrieval_strategy
        )
        # The provisional cosine cutoff applies to vector-only ranking. Hybrid
        # ranking also admits lexical-only results and uses RRF, not raw scales.
        accepted = retrieved
        if self.config.retrieval_strategy == "vector":
            accepted = [chunk for chunk in retrieved if chunk.distance is not None
                        and chunk.distance <= self.config.vector_distance_threshold]

        # Filesystem status is authoritative during the interval between vector and metadata updates.
        indexed = []
        for chunk in accepted:
            try:
                metadata = self.store.load_metadata(chunk.document_id)
            except Exception:
                continue
            if metadata.get("status") == "INDEXED":
                indexed.append(chunk)

        if not indexed:
            return self._refusal("No indexed evidence met the configured retrieval criteria.")

        generated = self.generator.generate(question, indexed)
        answer = str(generated.get("answer", "")).strip()
        allowed_ids = {chunk.chunk_id for chunk in indexed}
        selected_ids = generated.get("evidence_chunk_ids", [])
        selected_ids = list(dict.fromkeys(
            item for item in selected_ids if isinstance(item, str) and item in allowed_ids
        )) if isinstance(selected_ids, list) else []
        if not answer or not selected_ids:
            return self._refusal("The generation model did not provide a verifiable evidence reference.")

        selected = [chunk for chunk in indexed if chunk.chunk_id in set(selected_ids)]
        citations = []
        seen = set()
        for chunk in selected:
            key = (chunk.document_id, chunk.page_number)
            if key in seen:
                continue
            seen.add(key)
            citations.append({
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "page_number": chunk.page_number,
            })
        return {
            "answer": answer,
            "refused": False,
            "citations": citations,
            "retrieval_threshold": self.config.vector_distance_threshold,
            "threshold_is_provisional": True,
            "retrieval_strategy": self.config.retrieval_strategy,
            "vector_threshold_applied": self.config.retrieval_strategy == "vector",
        }

    def _refusal(self, reason: str) -> dict:
        return {
            "answer": "The indexed documents do not provide sufficient evidence to answer this question.",
            "refused": True,
            "reason": reason,
            "citations": [],
            "retrieval_threshold": self.config.vector_distance_threshold,
            "threshold_is_provisional": True,
            "retrieval_strategy": self.config.retrieval_strategy,
            "vector_threshold_applied": self.config.retrieval_strategy == "vector",
        }
