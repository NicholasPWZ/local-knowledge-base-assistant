from pathlib import Path

from app.core.config import Settings, get_settings


def test_defaults_are_correct():
    # Build a Settings object with no .env file — all defaults must hold.
    s = Settings(_env_file=None)

    assert s.llm_provider == "gemini"
    assert s.llm_model == "gemini-2.5-flash-lite-preview-06-17"
    assert s.llm_model_strong == "gemini-2.5-flash"
    assert s.embedding_provider == "local"
    assert s.embedding_model == "all-MiniLM-L6-v2"
    assert s.retrieval_top_k == 5
    assert s.chunk_size == 512
    assert s.chunk_overlap == 64
    assert isinstance(s.chroma_persist_dir, Path)
    assert isinstance(s.docs_dir, Path)


def test_env_overrides_defaults(tmp_path, monkeypatch):
    # Write a minimal .env to a temp file and point Settings at it.
    env_file = tmp_path / ".env"
    env_file.write_text("RETRIEVAL_TOP_K=10\nCHUNK_SIZE=256\n")

    s = Settings(_env_file=str(env_file))

    assert s.retrieval_top_k == 10
    assert s.chunk_size == 256
    # unset keys should still have their defaults
    assert s.chunk_overlap == 64


def test_get_settings_is_cached():
    get_settings.cache_clear()
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2  # same object — not loaded twice
