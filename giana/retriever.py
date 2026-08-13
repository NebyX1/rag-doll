"""retriever.py · Recuperación de contexto (Qwen3 Embedding GPU + Qdrant).

Orquesta la capa de búsqueda del RAG: toma una pregunta, la convierte en
vector con Qwen3-Embedding local en CUDA y busca los fragmentos más parecidos
en Qdrant. NO llama al LLM.

Mantiene la interfaz retrieve_context(question) para no romper LangGraph.
"""

from __future__ import annotations

import logging
import time

from giana.config import settings
from giana.embeddings import embed_query
from giana.formatting import format_context
from giana.qdrant_store import search_similar

logger = logging.getLogger(__name__)


def retrieve_context(
    question: str,
    top_k: int | None = None,
    embedding_provider: str = "local",
) -> tuple[list[dict], str]:
    """Recupera el contexto relevante para una pregunta.

    Pasos:
    1. Convierte la pregunta en vector (Qwen3 Embedding GPU).
    2. Busca en Qdrant los top_k fragmentos más parecidos.
    3. Filtra por SCORE_THRESHOLD.
    4. Formatea el contexto.

    Devuelve (documentos, texto_de_contexto). Si no hay resultados: ([], "").
    El parámetro embedding_provider se mantiene por compatibilidad de firma
    pero ahora siempre usa el embedding local.
    """
    k = top_k if top_k is not None else settings.TOP_K

    pregunta = (question or "").strip()
    if not pregunta:
        return [], ""

    started = time.perf_counter()
    query_vector = embed_query(pregunta)
    emb_elapsed = time.perf_counter() - started

    documents = search_similar(query_vector, top_k=k, collection_name=settings.qdrant_collection)

    if not documents:
        logger.info("[RAG] sin resultados | emb=%.3fs", emb_elapsed)
        return [], ""

    relevantes = [d for d in documents if d.get("score", 0.0) >= settings.SCORE_THRESHOLD]
    if not relevantes:
        logger.info("[RAG] sin resultados sobre threshold | emb=%.3fs", emb_elapsed)
        return [], ""

    context = format_context(relevantes)
    logger.info(
        "[RAG] query=%r | emb=%.3fs | hits=%d | relevantes=%d",
        pregunta[:60],
        emb_elapsed,
        len(documents),
        len(relevantes),
    )
    return relevantes, context