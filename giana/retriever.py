"""
retriever.py
============

Orquesta la recuperación de contexto: toma una pregunta, la convierte en
vector (embeddings) y busca los fragmentos más parecidos en Qdrant.

Es la "capa de búsqueda" del RAG. NO llama al modelo de lenguaje (eso es tarea
de ai_client_config.py).

Soporta dos proveedores de embeddings:
- "local": FastEmbed (giana.embeddings) + colección QDRANT_COLLECTION_NAME
- "featherless": Qwen3-Embedding (giana.featherless_embeddings) + colección QDRANT_COLLECTION_FEATHERLESS
"""

from __future__ import annotations

from giana.config import settings
from giana.formatting import format_context
from giana.qdrant_store import search_similar


def retrieve_context(
    question: str,
    top_k: int | None = None,
    embedding_provider: str = "local",
) -> tuple[list[dict], str]:
    """
    Recupera el contexto relevante para una pregunta.

    Pasos:
    1. Convierte la pregunta en un vector (FastEmbed o Featherless).
    2. Busca en Qdrant los `top_k` fragmentos más parecidos.
    3. Formatea esos fragmentos en un único texto de contexto.

    Devuelve una tupla:
        (lista_de_documentos, texto_de_contexto)

    Si no hay resultados, devuelve ([], "").
    """
    k = top_k if top_k is not None else settings.TOP_K

    pregunta = (question or "").strip()
    if not pregunta:
        return [], ""

    # 1) Pregunta -> vector.
    if embedding_provider == "featherless":
        from giana.featherless_embeddings import embed_text_featherless

        query_vector = embed_text_featherless(pregunta)
        collection_name = settings.QDRANT_COLLECTION_FEATHERLESS
    else:
        from giana.embeddings import embed_text

        query_vector = embed_text(pregunta)
        collection_name = settings.QDRANT_COLLECTION_NAME

    # 2) Búsqueda semántica en Qdrant.
    documents = search_similar(query_vector, top_k=k, collection_name=collection_name)

    if not documents:
        return [], ""

    # 2b) Filtramos por relevancia: descartamos fragmentos con baja similitud.
    relevantes = [
        d for d in documents if d.get("score", 0.0) >= settings.SCORE_THRESHOLD
    ]

    if not relevantes:
        return [], ""

    # 3) Formateamos el contexto para el prompt del modelo.
    context = format_context(relevantes)
    return relevantes, context