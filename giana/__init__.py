"""
Paquete principal de GIANA.

GIANA es un asistente RAG (Retrieval Augmented Generation) que responde
preguntas usando únicamente la información recuperada desde Qdrant.

Aquí solo exponemos las funciones más usadas para que importarlas sea cómodo:

    from giana import ask_giana
"""

from giana.graph import ask_giana, build_graph, stream_giana

__all__ = ["ask_giana", "build_graph", "stream_giana"]
