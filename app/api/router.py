import logging
import shutil
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------- Request / Response models ----------

class IngestRequest(BaseModel):
    docs_dir: Optional[str] = None
    reset: bool = False


class IngestResponse(BaseModel):
    n_documents: int
    n_chunks: int
    elapsed_seconds: float
    docs_dir: str


class ConversationTurnRequest(BaseModel):
    question: str
    answer: str


class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    history: list[ConversationTurnRequest] = []


class ChunkResponse(BaseModel):
    chunk_id: str
    source: str
    content: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    chunks: list[ChunkResponse]


class UploadResponse(BaseModel):
    uploaded: list[str]
    n_documents: int
    n_chunks: int
    elapsed_seconds: float


class ResetRequest(BaseModel):
    delete_files: bool = False


class ResetResponse(BaseModel):
    deleted_files: int


class DocumentInfo(BaseModel):
    name: str
    size_bytes: int
    modified_at: str   # ISO-8601


class DeleteDocumentResponse(BaseModel):
    deleted: str
    chunks_removed: int


# ---------- Endpoints ----------

@router.post("/ingest", response_model=IngestResponse)
def ingest_documents(req: IngestRequest) -> IngestResponse:
    """
    Triggers the ingestion pipeline.
    Loads documents from docs_dir (or DOCS_DIR from .env), chunks, embeds and stores them.
    """
    from app.services.ingest_service import ingest

    try:
        result = ingest(
            docs_dir=Path(req.docs_dir) if req.docs_dir else None,
            reset=req.reset,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        n_documents=result.n_documents,
        n_chunks=result.n_chunks,
        elapsed_seconds=result.elapsed_seconds,
        docs_dir=str(result.docs_dir),
    )


@router.post("/upload", response_model=UploadResponse)
def upload_documents(
    files: Annotated[list[UploadFile], File(description="Documents to ingest (.md, .txt, .pdf)")]
) -> UploadResponse:
    """
    Saves uploaded files to DOCS_DIR and re-runs the ingestion pipeline.
    Already-indexed documents are updated in place via upsert — no duplicates.
    """
    from app.core.config import get_settings

    settings = get_settings()
    docs_dir = settings.docs_dir
    docs_dir.mkdir(parents=True, exist_ok=True)

    _ALLOWED = {".md", ".txt", ".pdf", ".csv", ".xlsx"}
    saved: list[str] = []

    for upload in files:
        filename = upload.filename or "unnamed"
        suffix = Path(filename).suffix.lower()
        logger.info("upload received: %s (%s)", filename, suffix)
        if suffix not in _ALLOWED:
            raise HTTPException(
                status_code=422,
                detail=f"Tipo '{suffix}' não suportado. Permitidos: {', '.join(_ALLOWED)}",
            )
        dest = docs_dir / filename
        with dest.open("wb") as f:
            shutil.copyfileobj(upload.file, f)
        logger.info("file saved to disk: %s (%d bytes)", dest, dest.stat().st_size)
        saved.append(filename)

    logger.info("all files saved — starting ingest_files() for %s", saved)
    try:
        from app.services.ingest_service import ingest_files
        result = ingest_files(file_paths=[docs_dir / name for name in saved])
        logger.info("ingest_files() returned: %d docs, %d chunks, %.2fs",
                    result.n_documents, result.n_chunks, result.elapsed_seconds)
    except Exception as exc:
        logger.exception("ingest_files() raised an exception: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return UploadResponse(
        uploaded=saved,
        n_documents=result.n_documents,
        n_chunks=result.n_chunks,
        elapsed_seconds=result.elapsed_seconds,
    )


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    """Returns metadata for every supported document currently in DOCS_DIR."""
    from app.core.config import get_settings
    from datetime import datetime

    settings = get_settings()
    _SUPPORTED = {".md", ".txt", ".pdf", ".csv", ".xlsx"}
    docs: list[DocumentInfo] = []

    if not settings.docs_dir.exists():
        return docs

    for path in sorted(settings.docs_dir.iterdir()):
        if path.suffix.lower() in _SUPPORTED:
            stat = path.stat()
            docs.append(DocumentInfo(
                name=path.name,
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
            ))

    return docs


@router.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(filename: str) -> DeleteDocumentResponse:
    """
    Deletes a single document from disk and removes its chunks from the vector store.
    The filename must not contain path separators (flat DOCS_DIR only).
    """
    from app.core.config import get_settings
    from app.vectorstore.chroma_store import get_chroma_store

    if "/" in filename or "\\" in filename:
        raise HTTPException(status_code=422, detail="Filename must not contain path separators.")

    settings = get_settings()
    path = settings.docs_dir / filename

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Arquivo '{filename}' não encontrado.")

    chunks_removed = get_chroma_store().delete_by_source(filename)
    path.unlink()

    return DeleteDocumentResponse(deleted=filename, chunks_removed=chunks_removed)


@router.post("/reset", response_model=ResetResponse)
def reset_knowledge_base(req: ResetRequest) -> ResetResponse:
    """
    Wipes the Chroma vector store. If delete_files=True, also removes every
    supported document from DOCS_DIR. This action is irreversible.
    """
    from app.vectorstore.chroma_store import get_chroma_store
    from app.core.config import get_settings

    get_chroma_store().reset()

    deleted_files = 0
    if req.delete_files:
        settings = get_settings()
        _SUPPORTED = {".md", ".txt", ".pdf", ".csv", ".xlsx"}
        for path in settings.docs_dir.iterdir():
            if path.suffix.lower() in _SUPPORTED:
                path.unlink()
                deleted_files += 1

    return ResetResponse(deleted_files=deleted_files)


@router.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest) -> AskResponse:
    """
    Answers a question using the indexed knowledge base.
    Returns the answer text, source citations, and the raw chunks used.
    """
    from app.services.query_service import query
    from app.core.models import ConversationTurn

    if not req.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    history = [ConversationTurn(question=t.question, answer=t.answer) for t in req.history]

    try:
        result = query(req.question, top_k=req.top_k, history=history)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AskResponse(
        question=result.question,
        answer=result.answer,
        citations=result.citations,
        chunks=[
            ChunkResponse(
                chunk_id=c.chunk_id,
                source=str(c.source),
                content=c.content,
            )
            for c in result.chunks
        ],
    )
