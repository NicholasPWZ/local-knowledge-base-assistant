from pathlib import Path
from unittest.mock import patch

from app.core.models import Chunk

FAKE_CHUNKS = [
    Chunk(chunk_id="doc.md:0", source=Path("doc.md"), content="refund policy content"),
    Chunk(chunk_id="doc.md:1", source=Path("doc.md"), content="shipping policy content"),
]
FAKE_VECTOR = [0.1] * 384


def test_retrieve_returns_chunks():
    with (
        patch("app.retrieval.retriever.get_embedder") as mock_embedder,
        patch("app.retrieval.retriever.get_chroma_store") as mock_store,
    ):
        mock_embedder.return_value.embed_query.return_value = FAKE_VECTOR
        mock_store.return_value.search.return_value = FAKE_CHUNKS

        from app.retrieval.retriever import retrieve
        results = retrieve("what is the refund policy?", top_k=2)

    assert len(results) == 2
    assert results[0].chunk_id == "doc.md:0"


def test_retrieve_uses_settings_top_k_when_not_specified():
    with (
        patch("app.retrieval.retriever.get_embedder") as mock_embedder,
        patch("app.retrieval.retriever.get_chroma_store") as mock_store,
        patch("app.retrieval.retriever.get_settings") as mock_settings,
    ):
        mock_settings.return_value.retrieval_top_k = 3
        mock_embedder.return_value.embed_query.return_value = FAKE_VECTOR
        mock_store.return_value.search.return_value = FAKE_CHUNKS

        from app.retrieval.retriever import retrieve
        retrieve("some question")

        mock_store.return_value.search.assert_called_once_with(FAKE_VECTOR, top_k=3)
