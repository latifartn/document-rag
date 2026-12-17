import os
from dataclasses import replace

import pytest

from rag_ocr.config import settings


@pytest.mark.parametrize("updates", [
    {"pdf_max_size_mb": 0},
    {"pdf_max_pages": 0},
    {"chunk_size": 100, "chunk_overlap": 100},
    {"retrieval_top_k": 0},
    {"max_cosine_distance": 2.1},
])
def test_rejects_invalid_configuration(updates):
    with pytest.raises(ValueError):
        replace(settings, **updates)

def test_generation_model_defaults_to_qwen3b_and_remains_configurable():
    configured = os.getenv("GENERATION_MODEL_ID", "qwen2.5:3b")
    assert settings.generation_model_id == configured


def test_retrieval_strategy_and_rrf_are_configurable():
    configured = replace(settings, retrieval_strategy="bm25", rrf_k=30)
    assert configured.retrieval_strategy == "bm25"
    assert configured.rrf_k == 30

