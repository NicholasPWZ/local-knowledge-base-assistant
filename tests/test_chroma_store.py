from pathlib import Path

import pytest

from app.core.models import Chunk
from app.vectorstore.chroma_store import ChromaStore


@pytest.fixture
def store(tmp_path):
    # Each test gets its own isolated Chroma directory.
    return ChromaStore(persist_dir=tmp_path)


def make_chunk(name: str, index: int, content: str) -> Chunk:
    return Chunk(
        chunk_id=f"{name}:{index}",
        source=Path(f"data/docs/{name}"),
        content=content,
        metadata={"file_type": "txt", "chunk_index": index},
    )


def test_add_and_count(store):
    chunks = [make_chunk("a.txt", 0, "hello world")]
    vectors = [[0.1, 0.2, 0.3]]
    store.add_chunks(chunks, vectors)
    assert store.count() == 1


def test_add_empty_does_nothing(store):
    store.add_chunks([], [])
    assert store.count() == 0


def test_upsert_does_not_duplicate(store):
    chunk = make_chunk("a.txt", 0, "hello world")
    vector = [[0.1, 0.2, 0.3]]
    store.add_chunks([chunk], vector)
    store.add_chunks([chunk], vector)  # same chunk_id — should update, not duplicate
    assert store.count() == 1


def test_search_returns_most_similar_first(store):
    chunks = [
        make_chunk("a.txt", 0, "about refunds"),
        make_chunk("b.txt", 0, "chocolate cake recipe"),
    ]
    # Orthogonal vectors: each points in a different direction.
    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    store.add_chunks(chunks, vectors)

    # Query vector points in the direction of chunk 0.
    results = store.search(query_vector=[1.0, 0.0, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0].chunk_id == "a.txt:0"
    assert results[0].content == "about refunds"


def test_search_reconstructs_chunk_fields(store):
    chunk = make_chunk("guide.md", 2, "some content here")
    store.add_chunks([chunk], [[1.0, 0.0, 0.0]])

    results = store.search(query_vector=[1.0, 0.0, 0.0], top_k=1)
    result = results[0]

    assert result.chunk_id == "guide.md:2"
    assert result.source == Path("data/docs/guide.md")
    assert result.content == "some content here"
    assert result.metadata["chunk_index"] == 2


def test_search_top_k_limits_results(store):
    chunks = [make_chunk("a.txt", i, f"content {i}") for i in range(5)]
    vectors = [[float(i), 0.0, 0.0] for i in range(1, 6)]
    store.add_chunks(chunks, vectors)

    results = store.search(query_vector=[1.0, 0.0, 0.0], top_k=3)
    assert len(results) == 3


def test_reset_clears_all_chunks(store):
    chunks = [make_chunk("a.txt", 0, "content")]
    store.add_chunks(chunks, [[1.0, 0.0, 0.0]])
    assert store.count() == 1

    store.reset()
    assert store.count() == 0


def test_metadata_with_unsupported_types_does_not_crash(store):
    # Chroma only supports str/int/float/bool — list and None must be dropped silently.
    chunk = Chunk(
        chunk_id="x.md:0",
        source=Path("x.md"),
        content="test",
        metadata={"valid_key": 1, "bad_list": [1, 2, 3], "bad_none": None},
    )
    store.add_chunks([chunk], [[1.0, 0.0, 0.0]])
    results = store.search(query_vector=[1.0, 0.0, 0.0], top_k=1)
    assert results[0].chunk_id == "x.md:0"
    assert "valid_key" in results[0].metadata
    assert "bad_list" not in results[0].metadata
