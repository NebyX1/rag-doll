"""
qdrant_store.py
===============

Todo lo relacionado con Qdrant (la base de datos vectorial) vive aquí.

Responsabilidades:
- Crear el cliente de Qdrant.
- Asegurar que exista la colección (con vectores de 384 dimensiones y distancia Cosine).
- Insertar/actualizar documentos (upsert).
- Buscar documentos similares dado un vector.

Este módulo NO sabe nada de la interfaz (Streamlit) ni del proveedor de IA.

Soporta dos colecciones:
- Colección local (FastEmbed): settings.QDRANT_COLLECTION_NAME
- Colección Featherless (Qwen3-Embedding): settings.QDRANT_COLLECTION_FEATHERLESS

Las funciones aceptan `collection_name` y `vector_size` opcionales para no
romper las llamadas existentes que usan los defaults.
"""

from __future__ import annotations

import hashlib
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from giana.config import settings


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """
    Crea (una sola vez) el cliente de Qdrant a partir de la configuración.

    Soporta tanto Qdrant local (http://localhost:6333) como Qdrant Cloud
    (URL + API key).
    """
    return QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY or None,
    )


def ensure_collection_exists(
    collection_name: str | None = None,
    vector_size: int | None = None,
) -> None:
    """
    Crea la colección SOLO si no existe.

    Nunca borramos colecciones existentes automáticamente: eso evita pérdidas
    accidentales de datos. La colección usa:
    - size = vector_size (por defecto settings.VECTOR_SIZE)
    - distance = Cosine (buena para similitud semántica)
    """
    client = get_qdrant_client()
    name = collection_name or settings.QDRANT_COLLECTION_NAME
    size = vector_size if vector_size is not None else settings.VECTOR_SIZE

    if client.collection_exists(name):
        return

    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(
            size=size,
            distance=Distance.COSINE,
        ),
    )


def _stable_id(source: str, chunk_index: int, text: str) -> str:
    """
    Genera un ID estable (UUID determinista) para cada chunk.

    Usamos un hash de (fuente + índice + un trozo del texto). Así, si se vuelve
    a indexar el mismo documento, se sobreescribe el mismo punto en lugar de
    duplicarlo.
    """
    raw = f"{source}::{chunk_index}::{text[:64]}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    # Qdrant acepta UUID o enteros como ID. Convertimos el hash en un UUID.
    return str(uuid.UUID(digest[:32]))


def upsert_documents(
    chunks: list[dict],
    collection_name: str | None = None,
) -> int:
    """
    Inserta o actualiza una lista de chunks en Qdrant.

    Cada `chunk` es un diccionario con la forma:
        {
            "text": "contenido del fragmento",
            "vector": [0.1, 0.2, ...],     # 384 floats
            "source": "archivo.md",
            "chunk_index": 0,
            "metadata": {...}              # opcional
        }

    Devuelve la cantidad de puntos subidos.
    """
    if not chunks:
        return 0

    points: list[PointStruct] = []
    for chunk in chunks:
        text = chunk["text"]
        source = chunk.get("source", "desconocido")
        chunk_index = chunk.get("chunk_index", 0)

        point = PointStruct(
            id=_stable_id(source, chunk_index, text),
            vector=chunk["vector"],
            payload={
                "text": text,
                "source": source,
                "chunk_index": chunk_index,
                "metadata": chunk.get("metadata", {}),
            },
        )
        points.append(point)

    client = get_qdrant_client()
    client.upsert(collection_name=collection_name or settings.QDRANT_COLLECTION_NAME, points=points)
    return len(points)


def search_similar(
    vector: list[float],
    top_k: int = 5,
    collection_name: str | None = None,
) -> list[dict]:
    """
    Busca los `top_k` documentos más parecidos al vector dado.

    Devuelve una lista de diccionarios con el payload + el score de similitud.
    Si la colección no existe o hay un error, devolvemos lista vacía.
    """
    client = get_qdrant_client()
    name = collection_name or settings.QDRANT_COLLECTION_NAME

    if not client.collection_exists(name):
        return []

    results = client.query_points(
        collection_name=name,
        query=vector,
        limit=top_k,
        with_payload=True,
    )

    documents: list[dict] = []
    for hit in results.points:
        payload = hit.payload or {}
        documents.append(
            {
                "text": payload.get("text", ""),
                "source": payload.get("source", "desconocido"),
                "chunk_index": payload.get("chunk_index", 0),
                "metadata": payload.get("metadata", {}),
                "score": hit.score,
            }
        )
    return documents


def count_points(collection_name: str | None = None) -> int:
    """
    Devuelve cuántos puntos (chunks) hay en la colección.

    Si la colección no existe o hay un error de conexión, devuelve 0.
    """
    client = get_qdrant_client()
    name = collection_name or settings.QDRANT_COLLECTION_NAME

    try:
        if not client.collection_exists(name):
            return 0
        result = client.count(collection_name=name, exact=True)
        return int(result.count)
    except Exception:  # noqa: BLE001 - la UI solo quiere un número, no romper
        return 0


def collection_info(collection_name: str | None = None, vector_size: int | None = None) -> dict:
    """
    Devuelve información resumida y segura de la colección para mostrar en la UI.

    No expone claves ni datos sensibles.
    """
    name = collection_name or settings.QDRANT_COLLECTION_NAME
    client = get_qdrant_client()

    info = {
        "name": name,
        "exists": False,
        "points": 0,
        "vector_size": vector_size if vector_size is not None else settings.VECTOR_SIZE,
    }

    try:
        if client.collection_exists(name):
            info["exists"] = True
            info["points"] = count_points(name)
    except Exception:  # noqa: BLE001
        # Si no hay conexión, devolvemos los valores por defecto.
        pass

    return info


def reset_collection(collection_name: str | None = None) -> None:
    """
    Borra la colección y la vuelve a crear vacía.

    ATENCIÓN: esta operación elimina todos los puntos indexados. Solo debe
    llamarse cuando el usuario lo confirma explícitamente desde la UI.
    """
    client = get_qdrant_client()
    name = collection_name or settings.QDRANT_COLLECTION_NAME

    if client.collection_exists(name):
        client.delete_collection(name)

    ensure_collection_exists(name)