import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import get_settings
from app.embeddings.embedder import get_embedder
from app.ingestion.loaders import load_directory, load_document
from app.processing.chunker import chunk_documents
from app.vectorstore.chroma_store import get_chroma_store

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    n_documents: int
    n_chunks: int
    elapsed_seconds: float
    docs_dir: Path
    skipped_files: list[Path] = field(default_factory=list)


def ingest(docs_dir: Path | None = None, reset: bool = False) -> IngestResult:
    """
    Full ingestion pipeline: load → chunk → embed → store.

    docs_dir: overrides DOCS_DIR from .env (useful for scripts and tests).
    reset:    if True, wipes the vector store before ingesting (full re-index).
    """
    start = time.time()
    settings = get_settings()
    directory = docs_dir or settings.docs_dir

    store = get_chroma_store()

    if reset:
        store.reset()

    logger.info("ingest() started — dir=%s  reset=%s", directory, reset)

    documents = load_directory(directory)
    logger.info("load_directory() — %d document(s) loaded", len(documents))

    if not documents:
        return IngestResult(n_documents=0, n_chunks=0,
                            elapsed_seconds=time.time() - start, docs_dir=directory)

    chunks = chunk_documents(documents)
    logger.info("chunk_documents() — %d chunk(s) produced", len(chunks))

    logger.info("embed_texts() starting — %d chunk(s) to embed", len(chunks))
    vectors = get_embedder().embed_texts([c.content for c in chunks])
    logger.info("embed_texts() returned %d vector(s)", len(vectors))

    logger.info("add_chunks() starting — storing in Chroma")
    store.add_chunks(chunks, vectors)
    logger.info("add_chunks() done")

    elapsed = round(time.time() - start, 2)
    logger.info("ingest() finished in %ss — %d docs, %d chunks", elapsed, len(documents), len(chunks))

    return IngestResult(
        n_documents=len(documents),
        n_chunks=len(chunks),
        elapsed_seconds=elapsed,
        docs_dir=directory,
    )


def ingest_files(file_paths: list[Path]) -> IngestResult:
    """
    Ingests only the specified files, leaving all other indexed documents untouched.

    Used by the upload endpoint so that adding one new file does not trigger
    re-embedding of the entire knowledge base — which would be O(n) in the
    number of existing documents instead of O(1).
    """
    start = time.time()

    logger.info("ingest_files() started — %d file(s): %s",
                len(file_paths), [p.name for p in file_paths])

    existing = [p for p in file_paths if p.exists()]
    if not existing:
        logger.warning("ingest_files() — no files found on disk, aborting")
        return IngestResult(n_documents=0, n_chunks=0,
                            elapsed_seconds=round(time.time() - start, 2),
                            docs_dir=file_paths[0].parent if file_paths else Path("."))

    documents = []
    for p in existing:
        logger.info("loading file: %s (%s)", p.name, p.suffix)
        doc = load_document(p)
        logger.info("loaded: %s — content length=%d chars", p.name, len(doc.content))
        documents.append(doc)

    chunks = chunk_documents(documents)
    logger.info("chunking done — %d chunk(s) from %d document(s)", len(chunks), len(documents))

    if chunks:
        logger.info("embed_texts() starting — %d chunk(s) to embed", len(chunks))
        vectors = get_embedder().embed_texts([c.content for c in chunks])
        logger.info("embed_texts() returned %d vector(s)", len(vectors))

        logger.info("add_chunks() starting")
        get_chroma_store().add_chunks(chunks, vectors)
        logger.info("add_chunks() done")
    else:
        logger.warning("no chunks produced — nothing stored in Chroma")

    elapsed = round(time.time() - start, 2)
    logger.info("ingest_files() finished in %ss", elapsed)

    return IngestResult(
        n_documents=len(documents),
        n_chunks=len(chunks),
        elapsed_seconds=elapsed,
        docs_dir=existing[0].parent,
    )
