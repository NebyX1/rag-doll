"""
Paquete de ingesta de documentos.

Se encarga de leer documentos desde `data/documents/`, partirlos en fragmentos
(chunks), generar sus embeddings y subirlos a Qdrant.

Punto de entrada:
    python -m ingestion.ingest_to_qdrant
"""
