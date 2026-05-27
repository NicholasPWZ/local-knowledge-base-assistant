from dataclasses import dataclass

from app.core.config import get_settings
from app.core.models import Chunk, ConversationTurn
from app.generation.generator import GenerationResult, generate_answer
from app.retrieval.retriever import retrieve


@dataclass
class QueryResult:
    question: str
    answer: str
    chunks: list[Chunk]

    @property
    def citations(self) -> list[str]:
        return [c.chunk_id for c in self.chunks]


def query(
    question: str,
    top_k: int | None = None,
    history: list[ConversationTurn] | None = None,
) -> QueryResult:
    """
    Full query pipeline: (rewrite →) retrieve → generate.

    When history is provided, the question is first rewritten to be self-contained
    so that pronouns and implicit references resolve correctly during embedding.
    The history is also passed to the generator so the LLM can produce natural
    follow-up answers.

    When use_multi_query=True, retrieval runs multiple LLM-generated queries and
    merges results — enabling cross-document reasoning. Both features are orthogonal
    and can be combined.
    """
    settings = get_settings()
    history = history or []

    # Resolve pronouns / implicit references before embedding
    if history:
        from app.retrieval.query_rewriter import rewrite_query
        search_query = rewrite_query(question, history)
    else:
        search_query = question

    if settings.use_multi_query:
        from app.retrieval.multi_query import retrieve_multi_query
        k = top_k if top_k is not None else settings.multi_query_top_k
        chunks = retrieve_multi_query(search_query, top_k_per_query=k)
    else:
        chunks = retrieve(search_query, top_k=top_k)

    result: GenerationResult = generate_answer(question, chunks, history=history)

    return QueryResult(
        question=question,
        answer=result.answer,
        chunks=result.chunks,
    )
