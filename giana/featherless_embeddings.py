"""Embeddings remotos vía Featherless AI (Qwen3-Embedding).

No reemplaza a `embeddings.py` (FastEmbed local). Se usa exclusivamente en el
modo "Featherless Total" y opera sobre una colección Qdrant separada.
"""

from __future__ import annotations

import logging
from typing import Any

import requests

from giana.ai_client_config import AIClientError, _base_url, _build_headers
from giana.config import settings

logger = logging.getLogger(__name__)

_RETRIEVAL_INSTRUCTION = "Retrieve relevant passages for answering a Spanish-language tourism question."


def _embeddings_url() -> str:
    return f"{_base_url()}/embeddings"


def _embed_batch(input_texts: list[str], dimensions: int | None = None) -> list[list[float]]:
    if not input_texts:
        return []
    if not settings.featherless_model_embedding:
        raise AIClientError("Falta FEATHERLESS_MODEL_EMBEDDING en la configuración.")

    payload: dict[str, Any] = {
        "model": settings.featherless_model_embedding,
        "input": input_texts,
    }
    if dimensions is not None:
        payload["dimensions"] = dimensions

    try:
        response = requests.post(
            _embeddings_url(),
            headers=_build_headers(),
            json=payload,
            timeout=settings.featherless_embedding_timeout_seconds,
        )
    except requests.RequestException as exc:
        raise AIClientError(
            f"No se pudo conectar con el servicio de embeddings ({type(exc).__name__})."
        ) from exc

    if response.status_code != 200:
        response.encoding = "utf-8"
        detail = ""
        try:
            body = response.json()
            error = body.get("error", body) if isinstance(body, dict) else {}
            detail = str(error.get("message") or error.get("code") or "")[:300]
        except ValueError:
            pass
        suffix = f": {detail}" if detail else ""
        raise AIClientError(
            f"El servicio de embeddings respondió HTTP {response.status_code}{suffix}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise AIClientError("El servicio de embeddings devolvió JSON inválido.") from exc

    items = data.get("data", []) if isinstance(data, dict) else []
    vectors = [item.get("embedding", []) for item in items if isinstance(item, dict)]
    if not vectors:
        raise AIClientError("El servicio de embeddings no devolvió vectores.")
    return vectors


def embed_text_featherless(text: str) -> list[float]:
    """Genera un embedding remoto de un texto con Qwen3-Embedding."""
    safe_text = (text or "").strip()
    if not safe_text:
        return [0.0] * settings.featherless_embedding_dimensions
    vectors = _embed_batch([safe_text], settings.featherless_embedding_dimensions)
    return vectors[0] if vectors else [0.0] * settings.featherless_embedding_dimensions


def embed_texts_featherless(texts: list[str]) -> list[list[float]]:
    """Genera embeddings remotos en lote (batching) para la ingesta."""
    if not texts:
        return []
    safe_texts = [(t or "").strip() or " " for t in texts]
    return _embed_batch(safe_texts, settings.featherless_embedding_dimensions)