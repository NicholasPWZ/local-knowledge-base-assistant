from app.core.models import Chunk
from app.retrieval.retriever import retrieve


def generate_queries(question: str) -> list[str]:
    """
    Uses the LLM to expand one question into multiple search queries.

    Each generated query targets a different "hop" of information needed to
    answer the original question — e.g., one query for the event, another for
    the person, another for the statistic. This lets retrieval cross document
    boundaries that a single query would never reach.

    The original question is always included as the first query so we never
    lose the direct-match path.
    """
    from google import genai
    from app.core.config import get_settings

    settings = get_settings()
    prompt = f"""You are a search query generator for a document retrieval system.

Given the question below, generate exactly 3 different search queries that together
retrieve all the pieces of information needed to answer it.

Rules:
- Each query should target a DIFFERENT aspect or sub-topic of the question.
- Write one query per line.
- Output ONLY the queries — no numbering, no explanation, no extra text.

Question: {question}

Queries:"""

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
    )
    raw = response.text.strip()
    generated = [line.strip() for line in raw.splitlines() if line.strip()]

    # Always keep the original question; add LLM-generated ones (up to 3, no dupes)
    seen = {question}
    queries = [question]
    for q in generated[:3]:
        if q not in seen:
            seen.add(q)
            queries.append(q)

    return queries


def retrieve_multi_query(question: str, top_k_per_query: int = 3) -> list[Chunk]:
    """
    Runs retrieval for each generated query, then merges results.

    Deduplication is by chunk_id so the same chunk is never sent to the LLM
    twice even if multiple queries matched it. Order is preserved: chunks
    retrieved by earlier (higher-priority) queries appear first.
    """
    queries = generate_queries(question)

    seen_ids: set[str] = set()
    all_chunks: list[Chunk] = []

    for query in queries:
        for chunk in retrieve(query, top_k=top_k_per_query):
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                all_chunks.append(chunk)

    return all_chunks
