import json
from types import SimpleNamespace

from rag_ocr.ollama_client import OllamaAnswerGenerator
from rag_ocr.db import RetrievedChunk


class FakeOllama:
    def __init__(self):
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        content = json.dumps({"answer": "Supported answer", "evidence_chunk_ids": ["chunk-1"]})
        return SimpleNamespace(message=SimpleNamespace(content=content))


def test_answerer_passes_zero_keep_alive_to_ollama():
    fake = FakeOllama()
    chunk = RetrievedChunk("chunk-1", "a" * 64, "source.pdf", 1, 0, "evidence", 0.2)
    answerer = OllamaAnswerGenerator(model="generation-test", client=fake)

    result = answerer.generate("Question?", [chunk])

    assert fake.calls[0]["model"] == "generation-test"
    assert fake.calls[0]["keep_alive"] == 0
    assert result == {"answer": "Supported answer", "evidence_chunk_ids": ["chunk-1"]}

    system_prompt = fake.calls[0]["messages"][0]["content"]
    assert "Review all supplied evidence" in system_prompt
    assert "do not omit relevant supported facts" in system_prompt
    assert "Do not guess" in system_prompt
    assert "return an empty answer and no evidence IDs" in system_prompt
    assert "exactly the keys answer and evidence_chunk_ids" in system_prompt
    assert "only IDs shown in the supplied evidence" in system_prompt
    assert "Do not create citations, filenames, or page numbers" in system_prompt
