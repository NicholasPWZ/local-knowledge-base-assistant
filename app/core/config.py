from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All runtime configuration for the RAG pipeline.
    Values are read from the .env file (or real environment variables).
    Pydantic validates types and raises a clear error if a required field is missing.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # silently ignore unrecognised keys in .env
    )

    # --- LLM ---
    llm_provider: str = Field(default="gemini")
    gemini_api_key: str = Field(default="")
    llm_model: str = Field(default="gemini-2.5-flash-lite-preview-06-17")
    llm_model_strong: str = Field(default="gemini-2.5-flash")

    # --- Embeddings ---
    embedding_provider: str = Field(default="local")
    # Used when embedding_provider="local"
    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    # --- Vector store ---
    chroma_persist_dir: Path = Field(default=Path("./data/chroma"))

    # --- Document sources ---
    docs_dir: Path = Field(default=Path("./data/docs"))

    # --- Retrieval ---
    retrieval_top_k: int = Field(default=5)

    # --- Multi-Query Retrieval ---
    use_multi_query: bool = Field(default=False)
    multi_query_top_k: int = Field(default=3)

    # --- Chunking ---
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=64)
    # Larger chunk size for CSV/Excel — each chunk groups many rows so the
    # header overhead amortises across more data lines.
    table_chunk_size: int = Field(default=3000)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Returns the same Settings instance for the entire process lifetime.
    lru_cache means .env is read exactly once — not on every function call.
    Call get_settings.cache_clear() in tests to force a reload.
    """
    return Settings()
