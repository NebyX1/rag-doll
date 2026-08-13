"""ingest_to_qdrant.py · Ingesta de documentos a Qdrant con Qwen3-Embedding GPU.

Flujo:
    documentos -> chunking -> Qwen3 Embedding CUDA -> batching -> Qdrant 1024

Modificado para la nueva arquitectura: un único proveedor de embeddings
(Qwen3 local) y una única colección (giana_qwen3_1024).
"""

from __future__ import annotations

from typing import Callable

from giana.config import settings
from giana.embeddings import embed_texts
from giana.qdrant_store import ensure_collection_exists, upsert_documents
from ingestion.chunk_text import chunk_text
from ingestion.load_documents import DOCUMENTS_DIR, load_documents

ProgressCallback = Callable[[str, float], None]


def build_chunks(
    documents: list[dict],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[dict]:
    """Convierte documentos en chunks listos para indexar."""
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
    """Ejecuta la ingesta completa sobre documentos ya cargados.

    Devuelve: {"documents", "chunks", "points", "collection"}.
    """
    def report(msg: str, frac: float) -> None:
        if progress:
            progress(msg, frac)

    collection_name = settings.qdrant_collection
    vector_size = settings.embedding_dimensions

    report("Dividiendo documentos en chunks...", 0.1)
    chunks = build_chunks(documents, chunk_size=chunk_size, overlap=overlap)

    if not chunks:
        report("No se generaron chunks.", 1.0)
        return {
            "documents": len(documents),
            "chunks": 0,
            "points": 0,
            "collection": collection_name,
        }

    report(
        f"Generando embeddings de {len(chunks)} chunks (Qwen3-Embedding CUDA, batch={settings.embedding_batch_size})...",
        0.35,
    )
    textos = [c["text"] for c in chunks]
    vectores = embed_texts(textos)
    for chunk, vector in zip(chunks, vectores):
        chunk["vector"] = vector

    report(f"Asegurando colección {collection_name} ({vector_size} dim)...", 0.7)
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
    """Script CLI: indexa todos los documentos de la carpeta local."""
    print("=" * 60)
    print("GIANA · Ingesta con Qwen3-Embedding (CUDA)")
    print("=" * 60)

    documentos = load_documents()
    print(f"Carpeta de documentos : {DOCUMENTS_DIR}")
    print(f"Documentos encontrados: {len(documentos)}")
    print(f"Modelo embedding      : {settings.embedding_model}")
    print(f"Device                : CUDA")
    print(f"Dimensiones           : {settings.embedding_dimensions}")
    print(f"Batch                 : {settings.embedding_batch_size}")
    print(f"Colección             : {settings.qdrant_collection}")

    if not documentos:
        print(
            "\nNo hay documentos para indexar. "
            "Agrega archivos .txt, .md o .pdf en data/documents/ y vuelve a ejecutar."
        )
        return

    def log(msg: str, _frac: float) -> None:
        print(f"- {msg}")

    print("\nProcesando... (la primera vez se descarga el modelo de embeddings)")
    stats = ingest_documents(documentos, progress=log)

    print("-" * 60)
    print(f"Documentos : {stats['documents']}")
    print(f"Chunks     : {stats['chunks']}")
    print(f"Colección  : {stats['collection']}")
    print(f"Puntos     : {stats['points']}")
    print("\nIngesta completada con éxito.")


if __name__ == "__main__":
    main()