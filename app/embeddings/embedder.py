import logging
import os
import time
from functools import lru_cache

# These must be set before torch/sentence_transformers are imported.
# On Windows, PyTorch uses Intel MKL (not OpenMP) for matrix ops, so both
# MKL_NUM_THREADS and OMP_NUM_THREADS are needed.
# TOKENIZERS_PARALLELISM disables the Rust tokenizer's rayon thread pool.
# All three deadlock against FastAPI's sync-endpoint thread pool executor.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class Embedder:
    """
    Wraps either a local sentence-transformers model or the Google embedding API.
    The provider is chosen by EMBEDDING_PROVIDER in .env.

    Always use get_embedder() instead of instantiating this directly —
    it ensures the model is loaded only once for the lifetime of the process.
    """

    def __init__(self, provider: str, model: str, api_key: str = "") -> None:
        self.provider = provider

        if provider == "local":
            logger.info("Thread config — OMP_NUM_THREADS=%s  MKL_NUM_THREADS=%s  TOKENIZERS_PARALLELISM=%s",
                        os.environ.get("OMP_NUM_THREADS"),
                        os.environ.get("MKL_NUM_THREADS"),
                        os.environ.get("TOKENIZERS_PARALLELISM"))

            # Restrict PyTorch thread counts BEFORE loading the model.
            # The thread pool is initialised during model load — calling
            # set_num_threads after the fact has no effect.
            try:
                import torch
                logger.info("torch detected — calling set_num_threads(1) and set_num_interop_threads(1)")
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
                logger.info("torch thread limits applied")
            except Exception as exc:
                logger.warning("Could not set torch thread limits: %s", exc)

            logger.info("Loading SentenceTransformer model '%s' ...", model)
            t0 = time.time()
            self._local_model = SentenceTransformer(model)
            logger.info("Model loaded in %.2fs", time.time() - t0)

        elif provider == "gemini":
            from google import genai
            from google.genai import types as _genai_types
            self._gemini_client = genai.Client(
                api_key=api_key,
                http_options=_genai_types.HttpOptions(api_version="v1"),
            )
            self._gemini_model = model

        else:
            raise ValueError(
                f"Unknown embedding provider '{provider}'. "
                "Valid options: 'local', 'gemini'."
            )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embeds a batch of texts (document chunks at ingest time).
        Returns one vector per text.
        """
        if not texts:
            return []

        if self.provider == "local":
            logger.info("embed_texts() called — %d texts, first 60 chars: %r",
                        len(texts), texts[0][:60] if texts else "")
            t0 = time.time()
            vectors = self._local_model.encode(texts, batch_size=64, show_progress_bar=False)
            logger.info("embed_texts() done in %.2fs — %d vectors produced", time.time() - t0, len(vectors))
            return vectors.tolist()

        # provider == "gemini"
        # Gemini allows at most 100 texts per batch request.
        # Free tier: 100 RPM. We add a small delay between batches and retry
        # with exponential backoff on 429 so large ingestions don't fail.
        from google.genai import types
        from google.genai.errors import ClientError

        all_vectors: list[list[float]] = []
        batch_size = 100
        n_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_num = i // batch_size + 1
            logger.info("embed_texts() gemini batch %d/%d (%d texts)", batch_num, n_batches, len(batch))

            for attempt in range(5):
                try:
                    result = self._gemini_client.models.embed_content(
                        model=self._gemini_model,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type="retrieval_document"),
                    )
                    all_vectors.extend(e.values for e in result.embeddings)
                    break
                except ClientError as exc:
                    if exc.code == 429 and attempt < 4:
                        wait = 2 ** attempt * 5   # 5 → 10 → 20 → 40 seconds
                        logger.warning("429 rate limit — retrying batch %d in %ds (attempt %d/4)",
                                       batch_num, wait, attempt + 1)
                        time.sleep(wait)
                    else:
                        raise

            # Respect the 100 RPM limit: at least 0.7 s between batches.
            if i + batch_size < len(texts):
                time.sleep(0.7)

        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """
        Embeds a single query string at search time.

        For Google embeddings, task_type="retrieval_query" produces a vector
        optimised for matching against document vectors — using the wrong task
        type here degrades retrieval quality significantly.
        """
        if self.provider == "local":
            logger.debug("embed_query() called — %r", query[:60])
            t0 = time.time()
            vector = self._local_model.encode(query, show_progress_bar=False)
            logger.debug("embed_query() done in %.2fs", time.time() - t0)
            return vector.tolist()

        # provider == "gemini"
        from google.genai import types
        from google.genai.errors import ClientError

        for attempt in range(5):
            try:
                result = self._gemini_client.models.embed_content(
                    model=self._gemini_model,
                    contents=query,
                    config=types.EmbedContentConfig(task_type="retrieval_query"),
                )
                return result.embeddings[0].values
            except ClientError as exc:
                if exc.code == 429 and attempt < 4:
                    wait = 2 ** attempt * 5
                    logger.warning("429 rate limit on embed_query — retrying in %ds", wait)
                    time.sleep(wait)
                else:
                    raise


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """
    Returns the same Embedder instance for the lifetime of the process.
    The model is expensive to load — lru_cache ensures it happens exactly once.
    Call get_embedder.cache_clear() in tests to reset.
    """
    settings = get_settings()
    return Embedder(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=settings.gemini_api_key,
    )
