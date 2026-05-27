import math

import pytest

from app.embeddings.embedder import Embedder

# All tests use the local provider — no API key needed.
LOCAL_MODEL = "all-MiniLM-L6-v2"
EXPECTED_DIM = 384  # all-MiniLM-L6-v2 always produces 384-dimensional vectors


@pytest.fixture(scope="module")
def embedder():
    # scope="module" means the model is loaded once for all tests in this file.
    return Embedder(provider="local", model=LOCAL_MODEL)


def test_embed_texts_returns_correct_shape(embedder):
    texts = ["Hello world", "This is a test"]
    vectors = embedder.embed_texts(texts)

    assert len(vectors) == 2
    assert len(vectors[0]) == EXPECTED_DIM
    assert len(vectors[1]) == EXPECTED_DIM


def test_embed_texts_returns_plain_floats(embedder):
    vectors = embedder.embed_texts(["test"])
    # Chroma requires plain Python floats, not numpy types.
    assert isinstance(vectors[0][0], float)


def test_embed_query_returns_single_vector(embedder):
    vector = embedder.embed_query("What is the refund policy?")

    assert isinstance(vector, list)
    assert len(vector) == EXPECTED_DIM


def test_embed_texts_empty_input_returns_empty(embedder):
    assert embedder.embed_texts([]) == []


def test_similar_texts_have_high_cosine_similarity(embedder):
    v1 = embedder.embed_query("refund policy")
    v2 = embedder.embed_query("return and reimbursement rules")

    similarity = _cosine_similarity(v1, v2)
    assert similarity > 0.6, f"Expected similar texts to score > 0.6, got {similarity:.3f}"


def test_unrelated_texts_have_lower_similarity(embedder):
    v1 = embedder.embed_query("refund policy")
    v2 = embedder.embed_query("chocolate cake recipe")

    similarity = _cosine_similarity(v1, v2)
    assert similarity < 0.6, f"Expected unrelated texts to score < 0.6, got {similarity:.3f}"


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown embedding provider"):
        Embedder(provider="openai", model="text-embedding-3-small")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x ** 2 for x in a))
    norm_b = math.sqrt(sum(x ** 2 for x in b))
    return dot / (norm_a * norm_b)
