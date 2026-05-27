from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.logging_config import setup_logging
from app.api.router import router

setup_logging()

_UI_DIR = Path(__file__).parent.parent / "ui"

app = FastAPI(
    title="Local Knowledge Base Assistant",
    description="RAG API — ingest local documents and answer questions from them.",
    version="0.1.0",
)

app.include_router(router, prefix="/api")

# Serve static UI files (HTML, and any future assets like CSS/images)
app.mount("/ui", StaticFiles(directory=str(_UI_DIR)), name="ui")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(str(_UI_DIR / "index.html"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
