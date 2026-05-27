from functools import lru_cache
from pathlib import Path

import chromadb

from app.core.config import get_settings
from app.core.models import Chunk

# Single collection name for the entire knowledge base.
COLLECTION_NAME = "documents"


class ChromaStore:
    """
    Thin wrapper around a Chroma persistent collection.

    Handles the impedance mismatch between our Chunk dataclass and
    the flat string/int/float metadata that Chroma requires.
    """

    def __init__(self, persist_dir: Path) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            # cosine similarity is better than L2 for text embeddings:
            # it measures the angle between vectors, ignoring magnitude.
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """
        Persists chunks and their vectors.
        Uses upsert so re-ingesting a document updates existing chunks
        instead of creating duplicates.
        """
        if not chunks:
            return

        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors,
            documents=[c.content for c in chunks],
            metadatas=[_to_chroma_metadata(c) for c in chunks],
        )

    def search(self, query_vector: list[float], top_k: int) -> list[Chunk]:
        """
        Returns the top_k most similar chunks to query_vector.
        Results are ordered by similarity (most similar first).
        """
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas"],
        )

        chunks: list[Chunk] = []
        for chunk_id, content, metadata in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
        ):
            chunks.append(_from_chroma_metadata(chunk_id, content, metadata))

        return chunks

    def count(self) -> int:
        """Returns the total number of chunks currently indexed."""
        return self._collection.count()

    def delete_by_source(self, filename: str) -> int:
        """
        Removes all chunks that originated from a specific file.

        Relies on the chunk_id format "<filename>:<index>" — filters by prefix
        so we never touch chunks from other documents with similar names.
        """
        all_ids: list[str] = self._collection.get(include=[])["ids"]
        prefix = f"{filename}:"
        matching = [id_ for id_ in all_ids if id_.startswith(prefix)]
        if matching:
            self._collection.delete(ids=matching)
        return len(matching)

    def reset(self) -> None:
        """
        Deletes all indexed data and starts fresh.
        Used when you want to re-ingest everything from scratch.
        """
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )


def _to_chroma_metadata(chunk: Chunk) -> dict:
    """
    Converts a Chunk into a flat dict that Chroma accepts.
    Chroma only supports str, int, float, bool values — no Path, None, or nested dicts.
    """
    flat: dict = {"source": str(chunk.source)}
    for key, value in chunk.metadata.items():
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
        # silently drop unsupported types (lists, nested dicts, None, etc.)
    return flat


def _from_chroma_metadata(chunk_id: str, content: str, metadata: dict) -> Chunk:
    """
    Reconstructs a Chunk from the flat metadata Chroma returns.
    """
    source = Path(metadata.get("source", ""))
    # Everything except "source" goes back into chunk.metadata.
    chunk_meta = {k: v for k, v in metadata.items() if k != "source"}
    return Chunk(
        chunk_id=chunk_id,
        source=source,
        content=content,
        metadata=chunk_meta,
    )


@lru_cache(maxsize=1)
def get_chroma_store() -> ChromaStore:
    """
    Returns the same ChromaStore instance for the lifetime of the process.
    Call get_chroma_store.cache_clear() in tests to reset.
    """
    settings = get_settings()
    return ChromaStore(persist_dir=settings.chroma_persist_dir)
