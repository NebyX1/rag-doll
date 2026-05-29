"""
state.py
========

Define el "estado" que viaja por el grafo de LangGraph.

Piensa en el estado como una mochila de datos que se va llenando a medida
que la pregunta pasa por cada nodo del flujo:

    normalize -> fixed_answer -> retrieve -> generate

Cada nodo lee del estado y escribe en él. Usamos un TypedDict porque es
simple, ligero y deja claro qué campos existen.
"""

from __future__ import annotations

from typing import Optional, TypedDict


class GianaState(TypedDict, total=False):
    """
    Estado compartido del grafo.

    `total=False` significa que no todos los campos son obligatorios al inicio;
    se van completando durante el recorrido del grafo.
    """

    # Pregunta original tal cual la escribió el usuario.
    question: str

    # Pregunta normalizada (minúsculas, sin espacios extra) para comparaciones.
    normalized_question: str

    # Documentos recuperados desde Qdrant (lista de diccionarios).
    retrieved_docs: list

    # Texto del contexto ya formateado y concatenado para el prompt.
    context: str

    # Respuesta final que verá el usuario.
    answer: str

    # Ruta tomada en el grafo: "fixed" (respuesta fija) o "rag" (recuperación).
    route: str

    # Mensaje de error si algo falla. None si todo salió bien.
    error: Optional[str]
