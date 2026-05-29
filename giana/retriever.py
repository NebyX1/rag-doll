"""
retriever.py
============

Orquesta la recuperación de contexto: toma una pregunta, la convierte en
vector (embeddings) y busca los fragmentos más parecidos en Qdrant.

Es la "capa de búsqueda" del RAG. NO llama al modelo de lenguaje (eso es tarea
de ollama_client.py).
"""

from __future__ import annotations

from giana.config import settings
from giana.embeddings import embed_text
from giana.formatting import format_context
from giana.qdrant_store import search_similar


def retrieve_context(question: str, top_k: int | None = None) -> tuple[list[dict], str]:
    """
    Recupera el contexto relevante para una pregunta.

    Pasos:
    1. Convierte la pregunta en un vector.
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

    # 1) Pregunta -> vector de 384 dimensiones.
    query_vector = embed_text(pregunta)

    # 2) Búsqueda semántica en Qdrant.
    documents = search_similar(query_vector, top_k=k)

    if not documents:
        return [], ""

    # 2b) Filtramos por relevancia: descartamos fragmentos con baja similitud.
    #     Esto hace al RAG más "inteligente": evita que GIANA responda usando
    #     contexto poco relacionado con la pregunta.
    relevantes = [
        d for d in documents if d.get("score", 0.0) >= settings.SCORE_THRESHOLD
    ]

    # Si el umbral deja todo fuera pero sí había resultados, conservamos el
    # mejor para no quedarnos sin contexto cuando la pregunta es válida.
    if not relevantes:
        return [], ""

    # 3) Formateamos el contexto para el prompt del modelo.
    context = format_context(relevantes)
    return relevantes, context
