"""
ingest_to_qdrant.py
===================

Lógica de ingesta de documentos a Qdrant + script ejecutable por consola.

Este módulo expone funciones reutilizables para que las usen tanto:
- la línea de comandos (python -m ingestion.ingest_to_qdrant), como
- la interfaz visual (start_ingest.py).

Flujo de la ingesta:
1. Tomar documentos (cada uno: {text, source, metadata}).
2. Dividirlos en chunks.
3. Generar embeddings.
4. Crear la colección de Qdrant si no existe.
5. Hacer upsert de todos los chunks.
"""

from __future__ import annotations

from typing import Callable

from giana.config import settings
from giana.embeddings import embed_texts
from giana.qdrant_store import ensure_collection_exists, upsert_documents
from ingestion.chunk_text import chunk_text
from ingestion.load_documents import DOCUMENTS_DIR, load_documents

# Tipo de la función de progreso: recibe (mensaje, fraccion_0_a_1).
ProgressCallback = Callable[[str, float], None]


def build_chunks(
    documents: list[dict],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[dict]:
    """
    Convierte la lista de documentos en una lista de chunks listos para indexar.

    Cada chunk hereda la `source` y la `metadata` de su documento, y recibe un
    `chunk_index` que indica su posición dentro del documento.
    """
    todos_los_chunks: list[dict] = []

    for doc in documents:
        partes = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for indice, parte in enumerate(partes):
            todos_los_chunks.append(
                {
                    "text": parte,
                    "source": doc["source"],
                    "chunk_index": indice,
                    "metadata": doc.get("metadata", {}),
                }
            )

    return todos_los_chunks


def ingest_documents(
    documents: list[dict],
    chunk_size: int = 900,
    overlap: int = 150,
    progress: ProgressCallback | None = None,
    embedding_provider: str = "local",
) -> dict:
    """
    Ejecuta la ingesta completa sobre una lista de documentos ya cargados.

    `progress` es una función opcional para reportar avance a una UI.
    `embedding_provider` puede ser "local" (FastEmbed) o "featherless" (Qwen3-Embedding).
    Devuelve un diccionario con estadísticas:
        {"documents": int, "chunks": int, "points": int, "collection": str}
    """

    def report(msg: str, frac: float) -> None:
        if progress:
            progress(msg, frac)

    report("Dividiendo documentos en chunks...", 0.1)
    chunks = build_chunks(documents, chunk_size=chunk_size, overlap=overlap)

    if embedding_provider == "featherless":
        collection_name = settings.QDRANT_COLLECTION_FEATHERLESS
        vector_size = settings.featherless_embedding_dimensions
    else:
        collection_name = settings.QDRANT_COLLECTION_NAME
        vector_size = settings.VECTOR_SIZE

    if not chunks:
        report("No se generaron chunks.", 1.0)
        return {
            "documents": len(documents),
            "chunks": 0,
            "points": 0,
            "collection": collection_name,
        }

    report(f"Generando embeddings de {len(chunks)} chunks ({embedding_provider})...", 0.35)
    textos = [c["text"] for c in chunks]
    if embedding_provider == "featherless":
        from giana.featherless_embeddings import embed_texts_featherless

        vectores = embed_texts_featherless(textos)
    else:
        vectores = embed_texts(textos)
    for chunk, vector in zip(chunks, vectores):
        chunk["vector"] = vector

    report("Asegurando la colección en Qdrant...", 0.7)
    ensure_collection_exists(collection_name=collection_name, vector_size=vector_size)

    report("Subiendo puntos a Qdrant...", 0.85)
    subidos = upsert_documents(chunks, collection_name=collection_name)

    report("Ingesta completada.", 1.0)
    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "points": subidos,
        "collection": collection_name,
    }


def ingest_from_folder(
    chunk_size: int = 900,
    overlap: int = 150,
    progress: ProgressCallback | None = None,
) -> dict:
    """Carga los documentos de data/documents/ y los indexa."""
    documents = load_documents()
    return ingest_documents(
        documents, chunk_size=chunk_size, overlap=overlap, progress=progress
    )


def main() -> None:
    """Ejecuta el proceso completo desde consola, mostrando logs simples."""
    print("=" * 60)
    print("GIANA · Ingesta de documentos a Qdrant")
    print("=" * 60)

    documentos = load_documents()
    print(f"Carpeta de documentos : {DOCUMENTS_DIR}")
    print(f"Documentos encontrados: {len(documentos)}")

    if not documentos:
        print(
            "\nNo hay documentos para indexar. "
            "Agrega archivos .txt, .md o .pdf en data/documents/ y vuelve a ejecutar."
        )
        return

    def log(msg: str, _frac: float) -> None:
        print(f"- {msg}")

    print("Procesando... (la primera vez se descarga el modelo de embeddings)")
    stats = ingest_documents(documentos, progress=log)

    print("-" * 60)
    print(f"Documentos : {stats['documents']}")
    print(f"Chunks     : {stats['chunks']}")
    print(f"Colección  : {stats['collection']}")
    print(f"Puntos     : {stats['points']}")
    print("\nIngesta completada con éxito.")


if __name__ == "__main__":
    main()
