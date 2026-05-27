from dataclasses import dataclass

from app.core.config import get_settings
from app.core.models import Chunk, ConversationTurn

_NO_CONTEXT_ANSWER = (
    "I could not find relevant information in the provided documents to answer this question."
)


@dataclass
class GenerationResult:
    answer: str
    chunks: list[Chunk]

    @property
    def citations(self) -> list[str]:
        """Returns the chunk_id of every chunk used to generate the answer."""
        return [c.chunk_id for c in self.chunks]


def generate_answer(
    question: str,
    chunks: list[Chunk],
    history: list[ConversationTurn] | None = None,
) -> GenerationResult:
    """
    Builds a grounded prompt from the retrieved chunks and calls the LLM.
    If no chunks were retrieved, returns a safe fallback answer without calling the API.
    Optional history is included in the prompt so the model understands
    follow-up questions and references to previous answers.
    """
    if not chunks:
        return GenerationResult(answer=_NO_CONTEXT_ANSWER, chunks=[])

    context = _build_context(chunks)
    prompt = _build_prompt(question, context, history or [])
    answer = _call_llm(prompt)

    return GenerationResult(answer=answer, chunks=chunks)


def _build_context(chunks: list[Chunk]) -> str:
    """
    Formats chunks into a numbered context block.
    Each chunk is labelled with its chunk_id so the model can reference sources.
    """
    parts = []
    for chunk in chunks:
        parts.append(f"[Source: {chunk.chunk_id}]\n{chunk.content}")
    return "\n\n---\n\n".join(parts)


def _build_prompt(question: str, context: str, history: list[ConversationTurn]) -> str:
    """
    Constructs the full prompt sent to the LLM.

    The instruction to answer ONLY from context is what makes this RAG and not
    a plain LLM call — it prevents the model from using knowledge outside the documents.
    When history is present it is included before the question so the model can
    understand references like "ele", "isso", "aquele jogador", etc.
    """
    history_block = ""
    if history:
        turns = "\n".join(
            f"User: {turn.question}\nAssistant: {turn.answer}"
            for turn in history[-6:]  # last 6 turns max to avoid prompt bloat
        )
        history_block = f"\nConversation history (for context only — answer must still come from the documents below):\n{turns}\n"

    return f"""You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
- Answer solely based on the context below.
- If the answer is not present in the context, say exactly: "{_NO_CONTEXT_ANSWER}"
- Do not use any knowledge outside the provided context.
- Be concise and direct.
- When relevant, mention which source your answer came from using the [Source: ...] labels.
{history_block}
Context:
{context}

Question: {question}

Answer:"""


def _call_llm(prompt: str) -> str:
    """Sends the prompt to the configured Gemini model and returns the response text."""
    from google import genai

    settings = get_settings()
    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
    )
    return response.text
