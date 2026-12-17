"""Ollama embedding adapter with an injectable client for tests."""

from rag_ocr.config import settings


class OllamaEmbedder:
    def __init__(
        self,
        model: str = settings.embedding_model_id,
        base_url: str = settings.ollama_base_url,
        client=None,
    ):
        self.model = model
        self.base_url = base_url
        self.client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self.client
        if client is None:
            import ollama
            client = ollama.Client(host=self.base_url)
        response = client.embed(model=self.model, input=texts, keep_alive=0)
        embeddings = response.embeddings
        if len(embeddings) != len(texts):
            raise RuntimeError("Ollama returned a different number of embeddings than input texts.")
        return embeddings

"""Ollama generation with an allow-listed evidence ID response contract."""

import json

from rag_ocr.config import settings
from rag_ocr.db import RetrievedChunk


class OllamaAnswerGenerator:
    def __init__(self, model: str = settings.generation_model_id, base_url: str = settings.ollama_base_url, client=None):
        self.model = model
        self.base_url = base_url
        self.client = client

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> dict:
        client = self.client
        if client is None:
            import ollama
            client = ollama.Client(host=self.base_url)
        evidence = [
            {"chunk_id": chunk.chunk_id, "text": chunk.text}
            for chunk in chunks
        ]
        response = client.chat(
            model=self.model,
            format="json",
            keep_alive=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer carefully and thoroughly using only the supplied evidence. "
                        "Review all supplied evidence before answering and combine every relevant detail. "
                        "Give a complete, direct answer that addresses every part of the question; "
                        "do not omit relevant supported facts, distinctions, conditions, or requested items. "
                        "Preserve important names, numbers, dates, and qualifications exactly as supported. "
                        "Do not guess, fill gaps, rely on outside knowledge, or make unsupported assumptions. "
                        "If the evidence does not sufficiently support a complete answer, return an empty answer "
                        "and no evidence IDs. "
                        "Return valid JSON with exactly the keys answer and evidence_chunk_ids. "
                        "evidence_chunk_ids must be a list containing only IDs shown in the supplied evidence "
                        "that support the answer. Do not create citations, filenames, or page numbers."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({"question": question, "evidence": evidence}, ensure_ascii=False),
                },
            ],
        )
        try:
            data = json.loads(response.message.content)
        except (AttributeError, TypeError, json.JSONDecodeError):
            return {"answer": "", "evidence_chunk_ids": []}
        if not isinstance(data, dict):
            return {"answer": "", "evidence_chunk_ids": []}
        ids = data.get("evidence_chunk_ids", [])
        return {
            "answer": str(data.get("answer", "")).strip(),
            "evidence_chunk_ids": ids if isinstance(ids, list) else [],
        }
