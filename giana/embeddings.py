"""
embeddings.py
=============

Convierte texto en vectores numéricos (embeddings) usando FastEmbed.

Un "embedding" es una lista de números que representa el significado de un texto.
Textos parecidos tienen vectores parecidos, y eso es lo que permite la búsqueda
semántica en Qdrant.

¿Por qué FastEmbed y no sentence-transformers?
- FastEmbed (de Qdrant) usa ONNX Runtime, NO PyTorch.
- Es MUCHO más liviano: ideal para servidores sin GPU y despliegues en la nube.
- Usa exactamente el mismo modelo: paraphrase-multilingual-MiniLM-L12-v2 (384 dim).

Este módulo NO sabe nada de Qdrant ni del LLM: su única tarea es crear vectores.
"""

from __future__ import annotations

from functools import lru_cache

from fastembed import TextEmbedding

from giana.config import settings


@lru_cache(maxsize=1)
def _get_model() -> TextEmbedding:
    """
    Carga el modelo de embeddings una sola vez (cacheado).

    La primera vez descarga el modelo en formato ONNX (ligero). Las siguientes
    veces lo reutiliza desde la caché local. No requiere PyTorch.
    """
    return TextEmbedding(model_name=settings.EMBEDDING_MODEL_NAME)


def embed_text(text: str) -> list[float]:
    """
    Genera el embedding de UN texto.

    - Si el texto está vacío o es None, devolvemos un vector de ceros del
      tamaño correcto para no romper la búsqueda.
    - FastEmbed devuelve un array de numpy; lo convertimos a `list[float]`
      porque Qdrant espera listas de Python.
    """
    safe_text = (text or "").strip()
    if not safe_text:
        return [0.0] * settings.VECTOR_SIZE

    model = _get_model()
    # `embed` devuelve un generador; tomamos el primer (y único) vector.
    vector = next(iter(model.embed([safe_text])))
    return vector.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Genera embeddings para MUCHOS textos a la vez (más eficiente).

    Reemplazamos los textos vacíos por un espacio para que el modelo no falle,
    y luego codificamos todo en lote (batch).
    """
    if not texts:
        return []

    safe_texts = [(t or "").strip() or " " for t in texts]

    model = _get_model()
    return [vector.tolist() for vector in model.embed(safe_texts)]
