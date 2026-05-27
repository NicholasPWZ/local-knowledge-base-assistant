from pathlib import Path
from unittest.mock import MagicMock, patch

from app.core.models import Chunk
from app.generation.generator import (
    GenerationResult,
    _build_context,
    _build_prompt,
    generate_answer,
)

CHUNKS = [
    Chunk(chunk_id="manual.pdf:0", source=Path("manual.pdf"), content="Refunds are allowed within 30 days."),
    Chunk(chunk_id="manual.pdf:1", source=Path("manual.pdf"), content="Items must be unused."),
]


def test_generate_answer_no_chunks_returns_fallback():
    result = generate_answer("what is the policy?", chunks=[])
    assert isinstance(result, GenerationResult)
    assert result.chunks == []
    assert "could not find" in result.answer.lower()


def test_citations_property():
    result = GenerationResult(answer="some answer", chunks=CHUNKS)
    assert result.citations == ["manual.pdf:0", "manual.pdf:1"]


def test_build_context_labels_chunks():
    context = _build_context(CHUNKS)
    assert "[Source: manual.pdf:0]" in context
    assert "[Source: manual.pdf:1]" in context
    assert "Refunds are allowed within 30 days." in context


def test_build_context_separates_chunks_with_divider():
    context = _build_context(CHUNKS)
    assert "---" in context


def test_build_prompt_contains_question_and_context():
    prompt = _build_prompt("what is the policy?", "some context here")
    assert "what is the policy?" in prompt
    assert "some context here" in prompt
    assert "ONLY" in prompt  # the grounding instruction must be present


def test_generate_answer_calls_llm_and_returns_result():
    with patch("app.generation.generator._call_llm") as mock_llm:
        mock_llm.return_value = "Refunds are allowed within 30 days."
        result = generate_answer("what is the refund policy?", CHUNKS)

    assert result.answer == "Refunds are allowed within 30 days."
    assert result.chunks == CHUNKS
    assert result.citations == ["manual.pdf:0", "manual.pdf:1"]


def test_generate_answer_does_not_call_llm_when_no_chunks():
    with patch("app.generation.generator._call_llm") as mock_llm:
        generate_answer("anything", chunks=[])
        mock_llm.assert_not_called()
