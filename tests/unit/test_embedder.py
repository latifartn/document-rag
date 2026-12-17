from types import SimpleNamespace

from rag_ocr.ollama_client import OllamaEmbedder


class FakeOllama:
    def __init__(self):
        self.calls = []

    def embed(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(embeddings=[[0.1, 0.2] for _ in kwargs["input"]])


def test_embedder_batches_texts_and_uses_configured_model():
    fake = FakeOllama()
    result = OllamaEmbedder(model="embed-test", client=fake).embed(["one", "two"])
    assert result == [[0.1, 0.2], [0.1, 0.2]]
    assert fake.calls == [{"model": "embed-test", "input": ["one", "two"], "keep_alive": 0}]
