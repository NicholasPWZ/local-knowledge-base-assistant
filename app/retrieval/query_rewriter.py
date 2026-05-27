from app.core.models import ConversationTurn


def rewrite_query(question: str, history: list[ConversationTurn]) -> str:
    """
    Rewrites a question to be self-contained given the conversation history.

    Without history context, "e ele, quantos títulos tem?" is meaningless to
    the embedding model. This function uses the LLM to resolve pronouns and
    implicit references, producing a standalone query like
    "Quantos títulos mundiais tem Jairzinho?" that the embedder can search correctly.

    If there is no history, the original question is returned unchanged — no
    LLM call is made.
    """
    if not history:
        return question

    from google import genai
    from app.core.config import get_settings

    settings = get_settings()

    # Only the last 3 turns are sent — older context rarely matters for
    # resolving a pronoun, and keeping the prompt small saves tokens.
    recent = history[-3:]
    history_text = "\n".join(
        f"Usuário: {turn.question}\nAssistente: {turn.answer}"
        for turn in recent
    )

    prompt = f"""You are a query rewriter for a document search system.

Given the conversation history and the follow-up question, rewrite the follow-up
question so that it is completely self-contained — no pronouns, no implicit
references that require the history to understand.

Rules:
- Output ONLY the rewritten question. No explanation, no quotes, no extra text.
- If the question is already self-contained, return it unchanged.
- Keep the language of the original question.

Conversation history:
{history_text}

Follow-up question: {question}

Rewritten question:"""

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
    )
    rewritten = response.text.strip()

    # Fallback: if the model returns empty or garbage, use the original
    return rewritten if rewritten else question
