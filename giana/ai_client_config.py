"""Cliente agnóstico de IA para las llamadas de GIANA a Featherless."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Iterator
from urllib.parse import quote

import requests

from giana.config import settings

REQUEST_TIMEOUT = 120
METADATA_TIMEOUT = 10
logger = logging.getLogger(__name__)


class AIClientError(Exception):
    """Error seguro y agnóstico para fallos del proveedor de IA."""


def _configured_model(model: str | None = None) -> str:
    selected_model = model if model is not None else settings.featherless_model_base
    if not selected_model or not selected_model.strip():
        raise AIClientError("Falta FEATHERLESS_MODEL_BASE en la configuración de IA.")
    return selected_model.strip()


def _base_url() -> str:
    if not settings.featherless_base_url:
        raise AIClientError("Falta FEATHERLESS_BASE_URL en la configuración de IA.")
    return settings.featherless_base_url.rstrip("/")


def _build_chat_url() -> str:
    """Construye el endpoint OpenAI-compatible de chat completions."""
    return f"{_base_url()}/chat/completions"


def _build_headers() -> dict[str, str]:
    """Construye las cabeceras sin registrar ni exponer secretos."""
    if not settings.featherless_api_key:
        raise AIClientError("Falta FEATHERLESS_API_KEY en la configuración de IA.")

    headers = {
        "Authorization": f"Bearer {settings.featherless_api_key}",
        "Content-Type": "application/json",
        "X-Title": settings.giana_app_name,
    }
    if settings.giana_app_url:
        headers["HTTP-Referer"] = settings.giana_app_url
    return headers


def _build_payload(
    messages: list[dict[str, str]],
    stream: bool,
    model: str | None = None,
) -> dict[str, Any]:
    """Construye el cuerpo OpenAI Chat Completions para Featherless."""
    if not messages or any(
        msg.get("role") not in {"system", "user", "assistant"}
        or not isinstance(msg.get("content"), str)
        or not msg["content"].strip()
        for msg in messages
    ):
        raise AIClientError("La conversación contiene mensajes inválidos o vacíos.")

    payload = {
        "model": _configured_model(model),
        "messages": messages,
        "temperature": settings.ai_temperature,
        "top_p": settings.ai_top_p,
        "max_tokens": settings.ai_max_tokens,
        "stream": stream,
    }
    # Solo enviar chat_template_kwargs cuando el modelo lo soporta (ej: Nemotron
    # con enable_thinking). Qwen2.5-3B-Instruct NO usa thinking: no enviarle
    # kwargs de razonamiento evita overhead y comportamientos inesperados.
    model_id = payload["model"].lower()
    if settings.ai_enable_thinking is not None and any(
        keyword in model_id for keyword in ("nemotron", "gemma-4", "qwen3-")
    ):
        payload["chat_template_kwargs"] = {
            "enable_thinking": settings.ai_enable_thinking
        }
    return payload


def _log_request(messages: list[dict[str, str]], stream: bool, rag_context_chars: int) -> None:
    model_id = _configured_model().lower()
    reasoning_mode = "not_applicable"
    if any(keyword in model_id for keyword in ("nemotron", "gemma-4", "qwen3-")):
        reasoning_mode = str(settings.ai_enable_thinking).lower()
    logger.info(
        "[LLM] model=%s reasoning_mode=%s history_messages=%d rag_context_chars=%d max_tokens=%d stream=%s",
        _configured_model(),
        reasoning_mode,
        max(0, len(messages) - 2),
        rag_context_chars,
        settings.ai_max_tokens,
        stream,
    )


def _response_error(response: requests.Response) -> AIClientError:
    """Resume un error HTTP sin revelar una respuesta completa del proveedor."""
    response.encoding = "utf-8"
    detail = ""
    try:
        body = response.json()
        error = body.get("error", body) if isinstance(body, dict) else {}
        if isinstance(error, dict):
            detail = str(error.get("message") or error.get("code") or "")
    except ValueError:
        pass

    suffix = f": {detail[:300]}" if detail else ""
    return AIClientError(f"El proveedor de IA respondió HTTP {response.status_code}{suffix}")


def _parse_json_response(response: requests.Response) -> dict[str, Any]:
    response.encoding = "utf-8"
    try:
        data = response.json()
    except ValueError as exc:
        raise AIClientError("El proveedor de IA devolvió una respuesta JSON inválida.") from exc
    if not isinstance(data, dict):
        raise AIClientError("El proveedor de IA devolvió una respuesta con formato inválido.")
    return data


def _extract_answer(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            cleaned = content.strip()
            # Filtrar mensajes de error del modelo que aparecen como contenido.
            lowered = cleaned.lower()
            if "does not support image input" in lowered or ("cannot read" in lowered and "image" in lowered):
                raise AIClientError(
                    "El modelo reportó que no soporta entrada de imágenes. "
                    "Verificá que el contexto no contenga referencias a archivos multimedia."
                )
            return cleaned
    raise AIClientError("La respuesta del proveedor de IA no tiene el formato esperado.")


def generate_answer(
    messages: list[dict[str, str]],
    model: str | None = None,
    rag_context_chars: int = 0,
) -> str:
    """Genera una respuesta completa con el modelo configurado o indicado."""
    _log_request(messages, False, rag_context_chars)
    try:
        response = requests.post(
            _build_chat_url(),
            headers=_build_headers(),
            json=_build_payload(messages, stream=False, model=model),
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise AIClientError(
            f"No se pudo conectar con el proveedor de IA ({type(exc).__name__})."
        ) from exc

    if response.status_code != 200:
        raise _response_error(response)
    data = _parse_json_response(response)
    choices = data.get("choices", [])
    message = choices[0].get("message", {}) if choices else {}
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    answer = _extract_answer(data)
    logger.info(
        "[LLM] reasoning_content_present=%s reasoning_chars=%d content_chars=%d",
        bool(reasoning),
        len(reasoning) if isinstance(reasoning, str) else 0,
        len(answer),
    )
    return answer


def _parse_stream_event(line: str) -> tuple[dict[str, Any] | None, bool]:
    """Parsea una línea SSE y señala explícitamente el evento final `[DONE]`."""
    line = line.strip()
    if not line or line.startswith(":") or line.startswith("event:"):
        return None, False

    payload = line[5:].strip() if line.startswith("data:") else line
    if payload == "[DONE]":
        return None, True

    try:
        event = json.loads(payload)
    except ValueError as exc:
        raise AIClientError("El flujo del proveedor de IA contiene un evento inválido.") from exc
    if not isinstance(event, dict):
        raise AIClientError("El flujo del proveedor de IA contiene un evento inválido.")
    return event, False


def _extract_stream_content(event: dict[str, Any]) -> str:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    delta = choices[0].get("delta")
    content = delta.get("content") if isinstance(delta, dict) else None
    if not isinstance(content, str):
        return ""
    # Filtrar mensajes de error del modelo que aparecen como contenido
    # (ej: "Cannot read image.png (this model does not support image input)").
    # Estos aparecen cuando el modelo recibe contenido que interpreta como
    # referencia a imagen, pero no son respuestas válidas para el usuario.
    lowered = content.lower()
    if "does not support image input" in lowered or "cannot read" in lowered and "image" in lowered:
        return ""
    return content


def generate_answer_stream(
    messages: list[dict[str, str]],
    model: str | None = None,
    rag_context_chars: int = 0,
) -> Iterator[str]:
    """Entrega los fragmentos de texto de la respuesta SSE a medida que llegan."""
    _log_request(messages, True, rag_context_chars)
    reasoning_chars = 0
    content_chars = 0
    try:
        with requests.post(
            _build_chat_url(),
            headers=_build_headers(),
            json=_build_payload(messages, stream=True, model=model),
            timeout=REQUEST_TIMEOUT,
            stream=True,
        ) as response:
            # Los streams SSE sin charset pueden ser interpretados como latin-1
            # por requests. Decodificamos los bytes explícitamente como UTF-8.
            response.encoding = "utf-8"
            if response.status_code != 200:
                raise _response_error(response)

            for raw_line in response.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                try:
                    line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                except UnicodeDecodeError as exc:
                    raise AIClientError(
                        "El flujo del proveedor de IA no está codificado en UTF-8."
                    ) from exc
                event, is_done = _parse_stream_event(line)
                if is_done:
                    break
                if event is None:
                    continue
                choices = event.get("choices", [])
                delta = choices[0].get("delta", {}) if choices else {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if isinstance(reasoning, str):
                    reasoning_chars += len(reasoning)
                chunk = _extract_stream_content(event)
                if chunk:
                    content_chars += len(chunk)
                    yield chunk
    except requests.RequestException as exc:
        raise AIClientError(
            f"No se pudo conectar con el proveedor de IA ({type(exc).__name__})."
        ) from exc
    finally:
        logger.info(
            "[LLM] reasoning_content_present=%s reasoning_chars=%d content_chars=%d",
            reasoning_chars > 0,
            reasoning_chars,
            content_chars,
        )


def _model_url(model: str) -> str:
    # Featherless admite ids con barra; conservarla facilita diagnósticos legibles.
    return f"{_base_url()}/models/{quote(model, safe='/')}"


def get_model_info(model: str | None = None) -> dict[str, Any]:
    """Consulta el detalle de un modelo sin realizar una generación."""
    selected_model = _configured_model(model)
    try:
        response = requests.get(
            _model_url(selected_model), headers=_build_headers(), timeout=METADATA_TIMEOUT
        )
    except requests.RequestException as exc:
        raise AIClientError(
            f"No se pudo validar el modelo con el proveedor de IA ({type(exc).__name__})."
        ) from exc

    if response.status_code == 404:
        return {"id": selected_model, "exists": False}
    if response.status_code != 200:
        raise _response_error(response)
    return _parse_json_response(response)


@lru_cache(maxsize=2)
def validate_model_availability(model: str | None = None) -> dict[str, Any]:
    """Valida y cachea la disponibilidad remota de un modelo configurado."""
    try:
        selected_model = _configured_model(model)
    except AIClientError as exc:
        return {"model": model, "checked": False, "warning": str(exc)}
    try:
        details = get_model_info(selected_model)
    except AIClientError as exc:
        return {"model": selected_model, "checked": False, "warning": str(exc)}

    if not details.get("exists", True):
        return {
            "model": selected_model,
            "checked": True,
            "exists": False,
            "active": False,
            "available_on_current_plan": None,
            "warning": "El modelo configurado no existe en el proveedor de IA.",
        }

    active = details.get("status") == "active"
    available_on_plan = details.get("available_on_current_plan")
    warning = None
    if not active:
        warning = "El modelo configurado no está activo en el proveedor de IA."
    elif available_on_plan is False:
        warning = "El modelo configurado no está disponible en el plan actual."

    return {
        "model": selected_model,
        "checked": True,
        "exists": True,
        "active": active,
        "available_on_current_plan": available_on_plan,
        "details": details,
        "warning": warning,
    }


def get_plan_details() -> dict[str, Any]:
    """Consulta los límites del plan de Featherless bajo demanda."""
    try:
        response = requests.get(
            f"{_base_url()}/plan", headers=_build_headers(), timeout=METADATA_TIMEOUT
        )
    except requests.RequestException as exc:
        raise AIClientError(
            f"No se pudo consultar el plan del proveedor de IA ({type(exc).__name__})."
        ) from exc

    if response.status_code != 200:
        raise _response_error(response)
    return _parse_json_response(response)
