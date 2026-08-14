"""
graph.py
========

El corazón del flujo: orquesta el RAG con LangGraph.

LangGraph nos deja describir el proceso como un grafo de "nodos" (funciones)
por los que viaja el estado (ver state.py). El flujo es:

    START
      -> normalize_node      (limpia la pregunta)
      -> fixed_answer_node   (¿es una pregunta de respuesta fija?)
           - si hay respuesta fija -> END
           - si no                 -> retrieve_node
      -> retrieve_node       (busca contexto en Qdrant)
       -> generate_node       (pide la respuesta al proveedor de IA)
      -> END

Esta versión es un RAG DETERMINISTA y simple. En el futuro, aquí se podría
evolucionar hacia un "agentic RAG" añadiendo nodos con herramientas (tools),
re-ranking, o decisiones de búsqueda múltiple. (Ver comentarios al final.)
"""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from giana.ai_client_config import AIClientError, generate_answer, generate_answer_stream
from giana.conversation import build_chat_messages
from giana.formatting import build_user_prompt
from giana.guardrails import answer_fixed_question, normalize_question
from giana.prompts import FALLBACK_ANSWER, SYSTEM_PROMPT
from giana.retriever import retrieve_context
from giana.state import GianaState

logger = logging.getLogger(__name__)

RETRIEVAL_ERROR = "No se pudo consultar la base documental de GIANA (Qdrant)."
RETRIEVAL_WARNING = (
    "Ahora no puedo consultar mis fuentes verificadas, pero puedo orientarte de forma general."
)


# -------------------------------------------------------------------------
# NODOS DEL GRAFO
# Cada nodo recibe el estado y devuelve los campos que quiere actualizar.
# -------------------------------------------------------------------------


def normalize_node(state: GianaState) -> GianaState:
    """Limpia y normaliza la pregunta del usuario."""
    normalized = normalize_question(state.get("question", ""))
    return {"normalized_question": normalized}


def fixed_answer_node(state: GianaState) -> GianaState:
    """
    Comprueba si la pregunta tiene una respuesta fija (identidad, etc.).

    Si la tiene, escribe `answer` y marca la ruta como "fixed".
    Si no, no escribe `answer` (el grafo seguirá hacia la recuperación).
    """
    respuesta = answer_fixed_question(state.get("normalized_question", ""))
    if respuesta is not None:
        return {"answer": respuesta, "route": "fixed"}
    return {"route": "rag"}


def retrieve_node(state: GianaState) -> GianaState:
    """Recupera el contexto relevante desde Qdrant."""
    try:
        docs, context = retrieve_context(state.get("question", ""))
        return {"retrieved_docs": docs, "context": context}
    except Exception:  # noqa: BLE001 - el detalle queda en el log del servidor
        logger.warning("No se pudo recuperar contexto desde Qdrant.", exc_info=True)
        return {
            "retrieved_docs": [],
            "context": "",
            "error": RETRIEVAL_ERROR,
        }


def generate_node(state: GianaState) -> GianaState:
    """
    Genera la respuesta final con el proveedor de IA configurado.

    GIANA SIEMPRE conversa a través del modelo, haya o no contexto:
    - Con contexto: lo usa como fuente principal para responder con datos.
    - Sin contexto (saludos, charla, temas sin documentos): responde igual, de
      forma natural y honesta, sin inventar datos concretos.

    La frase de respaldo solo se usa si el modelo no devuelve nada o falla.
    """
    context = state.get("context", "")
    user_prompt = build_user_prompt(state.get("question", ""), context)

    try:
        messages = build_chat_messages(SYSTEM_PROMPT, [], user_prompt)
        answer = generate_answer(messages, rag_context_chars=len(context))
        return {"answer": answer or FALLBACK_ANSWER}
    except AIClientError as exc:
        return {
            "answer": "Lo siento, ahora mismo no puedo generar una respuesta. "
            "Inténtalo de nuevo en unos minutos.",
            "error": str(exc),
        }


# -------------------------------------------------------------------------
# ENRUTAMIENTO CONDICIONAL
# -------------------------------------------------------------------------


def _route_after_fixed(state: GianaState) -> str:
    """
    Decide a dónde ir después del nodo de respuestas fijas.

    - Si ya hay `answer` -> terminamos (END).
    - Si no -> vamos a recuperar contexto (retrieve).
    """
    if state.get("answer"):
        return "end"
    return "retrieve"


# -------------------------------------------------------------------------
# CONSTRUCCIÓN DEL GRAFO
# -------------------------------------------------------------------------


def build_graph():
    """
    Construye y compila el grafo de LangGraph.

    Devuelve un objeto "compilado" que se puede invocar con `.invoke(estado)`.
    """
    builder = StateGraph(GianaState)

    # Registramos los nodos.
    builder.add_node("normalize", normalize_node)
    builder.add_node("fixed_answer", fixed_answer_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)

    # Definimos las conexiones (aristas) entre nodos.
    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "fixed_answer")

    # Arista condicional: según haya o no respuesta fija.
    builder.add_conditional_edges(
        "fixed_answer",
        _route_after_fixed,
        {
            "end": END,
            "retrieve": "retrieve",
        },
    )

    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()


# Compilamos el grafo una sola vez al importar el módulo (es reutilizable).
_GRAPH = build_graph()


def ask_giana(question: str) -> dict:
    """
    Punto de entrada principal para hacer una pregunta a GIANA.

    Ejecuta el grafo y devuelve un diccionario con:
        {
            "answer": str,            # respuesta final
            "retrieved_docs": list,   # documentos usados como contexto
            "context": str,           # contexto concatenado
            "error": str | None,      # mensaje de error (si lo hubo)
        }

    Capturamos cualquier excepción para que Streamlit nunca se rompa.
    """
    estado_inicial: GianaState = {"question": question or ""}

    try:
        resultado = _GRAPH.invoke(estado_inicial)
    except Exception as exc:  # noqa: BLE001 - blindaje para la UI
        return {
            "answer": "Ocurrió un error inesperado al procesar tu pregunta.",
            "retrieved_docs": [],
            "context": "",
            "error": str(exc),
        }

    return {
        "answer": resultado.get("answer", FALLBACK_ANSWER),
        "retrieved_docs": resultado.get("retrieved_docs", []),
        "context": resultado.get("context", ""),
        "error": resultado.get("error"),
    }


def stream_giana(question: str, holder: dict | None = None, embedding_provider: str = "local"):
    """
    Versión en STREAMING de `ask_giana`: devuelve un GENERADOR que va
    entregando el texto de la respuesta a medida que se produce.

    Esto mejora mucho la velocidad PERCIBIDA en la interfaz: la respuesta
    aparece progresivamente en lugar de esperar a que termine.

    - `holder` (opcional): diccionario que se rellena con metadatos útiles
      para la UI una vez terminada la generación:
          holder["retrieved_docs"] -> documentos usados como fuente
          holder["context"]        -> contexto concatenado
          holder["error"]          -> mensaje de error (si lo hubo)

    - `embedding_provider` se mantiene por compatibilidad de firma pero
      ahora siempre usa el embedding local (Qwen3-Embedding GPU).

    Lógica:
    1) Normaliza y comprueba respuestas fijas (identidad) -> se devuelven enteras.
    2) Si no, recupera contexto en Qdrant y transmite la respuesta del modelo.
    """
    if holder is None:
        holder = {}
    holder.setdefault("retrieved_docs", [])
    holder.setdefault("context", "")
    holder.setdefault("error", None)

    pregunta = question or ""

    # 1) Respuestas fijas (identidad): no gastamos modelo ni Qdrant.
    normalizada = normalize_question(pregunta)
    fija = answer_fixed_question(normalizada)
    if fija is not None:
        yield fija
        return

    # 2) Recuperación de contexto (no streaming; es rápido).
    try:
        docs, context = retrieve_context(pregunta)
        holder["retrieved_docs"] = docs
        holder["context"] = context
    except Exception:  # noqa: BLE001 - el detalle queda en el log del servidor
        logger.warning("No se pudo recuperar contexto desde Qdrant.", exc_info=True)
        holder["retrieval_warning"] = RETRIEVAL_WARNING
        holder["error"] = RETRIEVAL_ERROR
        docs, context = [], ""

    user_prompt = build_user_prompt(pregunta, context)

    # 3) Generación en streaming.
    try:
        algo_emitido = False
        messages = build_chat_messages(SYSTEM_PROMPT, [], user_prompt)
        for chunk in generate_answer_stream(messages, rag_context_chars=len(context)):
            algo_emitido = True
            yield chunk
        if not algo_emitido:
            yield FALLBACK_ANSWER
    except AIClientError as exc:
        holder["error"] = str(exc)
        yield (
            "Uy, ahora mismo no puedo generar la respuesta. "
            "¿Probamos de nuevo en un ratito?"
        )


# -------------------------------------------------------------------------
# EVOLUCIÓN FUTURA (agentic RAG)
# -------------------------------------------------------------------------
# Ideas para más adelante, sin complicar esta versión:
#  - Añadir un nodo "grade_documents" que evalúe si el contexto es relevante.
#  - Añadir un nodo "rewrite_query" para reformular preguntas pobres.
#  - Permitir múltiples rondas de búsqueda (loop) hasta tener buen contexto.
#  - Incorporar herramientas (tools) con un nodo de tipo agente.
