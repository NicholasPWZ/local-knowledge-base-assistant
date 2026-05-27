from pathlib import Path
from unittest.mock import MagicMock, patch

from app.core.models import Chunk, Document
from app.services.query_service import QueryResult, query


FAKE_CHUNKS = [
    Chunk(chunk_id="a.md:0", source=Path("a.md"), content="refund content"),
]


def test_query_result_citations():
    result = QueryResult(
        question="what?",
        answer="some answer",
        chunks=FAKE_CHUNKS,
    )
    assert result.citations == ["a.md:0"]


def test_query_result_empty_chunks():
    result = QueryResult(question="what?", answer="no info", chunks=[])
    assert result.citations == []


def test_query_calls_retrieve_and_generate():
    with (
        patch("app.services.query_service.retrieve") as mock_retrieve,
        patch("app.services.query_service.generate_answer") as mock_generate,
    ):
        mock_retrieve.return_value = FAKE_CHUNKS
        mock_generate.return_value = MagicMock(answer="The answer.", chunks=FAKE_CHUNKS)

        result = query("what is the refund policy?", top_k=3)

    mock_retrieve.assert_called_once_with("what is the refund policy?", top_k=3)
    mock_generate.assert_called_once_with("what is the refund policy?", FAKE_CHUNKS)
    assert result.answer == "The answer."
    assert result.chunks == FAKE_CHUNKS


def test_ingest_returns_result_with_correct_counts():
    fake_docs = [Document(source=Path("a.md"), content="word " * 200)]
    fake_chunks = [
        Chunk(chunk_id="a.md:0", source=Path("a.md"), content="word " * 100),
        Chunk(chunk_id="a.md:1", source=Path("a.md"), content="word " * 100),
    ]
    fake_vectors = [[0.1] * 384, [0.2] * 384]

    with (
        patch("app.services.ingest_service.load_directory", return_value=fake_docs),
        patch("app.services.ingest_service.chunk_documents", return_value=fake_chunks),
        patch("app.services.ingest_service.get_embedder") as mock_embedder,
        patch("app.services.ingest_service.get_chroma_store") as mock_store,
    ):
        mock_embedder.return_value.embed_texts.return_value = fake_vectors
        mock_store.return_value.count.return_value = 2

        from app.services.ingest_service import ingest
        result = ingest(docs_dir=Path("data/docs"))

    assert result.n_documents == 1
    assert result.n_chunks == 2
