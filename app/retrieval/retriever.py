from app.core.config import get_settings
from app.core.models import Chunk
from app.embeddings.embedder import get_embedder
from app.vectorstore.chroma_store import get_chroma_store


def retrieve(question: str, top_k: int | None = None) -> list[Chunk]:
    """
    Embeds the question and returns the top_k most relevant chunks from Chroma.
    This is the bridge between the user's natural language question and the stored vectors.
    """
    settings = get_settings()
    k = top_k if top_k is not None else settings.retrieval_top_k

    query_vector = get_embedder().embed_query(question)
    return get_chroma_store().search(query_vector, top_k=k)
