"""Estado conversacional puro de GIANA.

Este módulo no conoce Streamlit, Qdrant, STT, LLM ni TTS. Solo proyecta el
historial canónico a mensajes de chat y crea una query contextual breve para
retrieval.
"""

from __future__ import annotations

from giana.config import settings


def history_for_llm(
    messages: list[dict],
    *,
    current_turn_id: int | None = None,
    max_turns: int | None = None,
) -> list[dict[str, str]]:
    """Devuelve mensajes anteriores, solo role/content y limitados por turnos."""
    limit = max_turns if max_turns is not None else settings.conversation_max_turns
    canonical = [
        {"role": msg["role"], "content": str(msg.get("content", "")).strip()}
        for msg in messages
        if msg.get("role") in {"user", "assistant"}
        and msg.get("content")
        and (current_turn_id is None or msg.get("turn_id") != current_turn_id)
    ]
    return canonical[-(limit * 2) :] if limit > 0 else []


def build_retrieval_query(
    history: list[dict[str, str]],
    current_question: str,
    *,
    max_chars: int | None = None,
) -> str:
    """Contextualiza determinísticamente el embedding con el último turno."""
    limit = max_chars if max_chars is not None else settings.retrieval_history_chars
    previous_user = next(
        (msg["content"] for msg in reversed(history) if msg["role"] == "user"),
        "",
    )
    previous_assistant = next(
        (msg["content"] for msg in reversed(history) if msg["role"] == "assistant"),
        "",
    )
    context = "\n".join(
        part
        for part in (
            f"Pregunta anterior: {previous_user}" if previous_user else "",
            f"Respuesta anterior: {previous_assistant}" if previous_assistant else "",
        )
        if part
    )
    context = context[:limit].strip()
    if not context:
        return current_question.strip()
    return f"Contexto conversacional:\n{context}\n\nPregunta actual:\n{current_question.strip()}"


def build_chat_messages(
    system_prompt: str,
    history: list[dict[str, str]],
    current_prompt: str,
) -> list[dict[str, str]]:
    """Compone SYSTEM + historia anterior + usuario actual enriquecido por RAG."""
    return [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": current_prompt},
    ]
