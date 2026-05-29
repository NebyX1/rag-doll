"""
ollama_client.py
================

Cliente aislado para hablar con Ollama Cloud (el modelo de lenguaje).

Aquí ocurre la "generación" del RAG: le pasamos el prompt del sistema y el
prompt del usuario (con el contexto) y obtenemos la respuesta final.

Mantener esto aislado permite, en el futuro, cambiar el proveedor del modelo
sin tocar el resto del proyecto.
"""

from __future__ import annotations

import json

import requests

from giana.config import settings

# Tiempo máximo de espera (segundos) para la respuesta del modelo.
REQUEST_TIMEOUT = 120


class OllamaError(Exception):
    """Error claro y específico para fallos al hablar con Ollama."""


def _build_chat_url() -> str:
    """
    Construye la URL del endpoint de chat de forma robusta.

    Ollama nativo usa: {base}/api/chat
    Aceptamos dos formas comunes de OLLAMA_BASE_URL:
      - https://ollama.com         -> https://ollama.com/api/chat
      - https://ollama.com/api     -> https://ollama.com/api/chat
    """
    base = settings.OLLAMA_BASE_URL.rstrip("/")

    if base.endswith("/api"):
        return f"{base}/chat"
    return f"{base}/api/chat"


def _build_headers() -> dict:
    """Cabeceras HTTP, con Authorization solo si hay API key."""
    headers = {"Content-Type": "application/json"}
    if settings.OLLAMA_API_KEY:
        headers["Authorization"] = f"Bearer {settings.OLLAMA_API_KEY}"
    return headers


def _build_payload(system_prompt: str, user_prompt: str, stream: bool) -> dict:
    """
    Arma el cuerpo de la petición a Ollama.

    - `num_ctx`: ventana de contexto (8k por defecto) para leer más fragmentos.
    - `think`: razonamiento interno. Desactivado por defecto para responder rápido.
    """
    payload = {
        "model": settings.OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": stream,
        "think": settings.OLLAMA_THINK,
        "options": {
            "temperature": settings.LLM_TEMPERATURE,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    }
    return payload


def generate_answer(system_prompt: str, user_prompt: str) -> str:
    """
    Envía la conversación a Ollama Cloud y devuelve el texto de la respuesta
    completa (sin streaming).

    Usamos el endpoint nativo de Ollama (POST {base}/api/chat).
    """
    url = _build_chat_url()
    headers = _build_headers()
    payload = _build_payload(system_prompt, user_prompt, stream=False)

    try:
        response = requests.post(
            url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as exc:
        raise OllamaError(f"No se pudo conectar con Ollama: {exc}") from exc

    if response.status_code != 200:
        # Mensaje claro pero sin filtrar la API key.
        raise OllamaError(
            f"Ollama respondió con error HTTP {response.status_code}: "
            f"{response.text[:300]}"
        )

    data = response.json()

    # Respuesta del endpoint nativo de Ollama: data["message"]["content"].
    message = data.get("message")
    if isinstance(message, dict) and "content" in message:
        return (message["content"] or "").strip()

    # Compatibilidad opcional con formato estilo OpenAI.
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        return (choices[0].get("message", {}).get("content", "") or "").strip()

    raise OllamaError("La respuesta de Ollama no tiene el formato esperado.")


def generate_answer_stream(system_prompt: str, user_prompt: str):
    """
    Igual que `generate_answer`, pero DEVUELVE UN GENERADOR que va entregando
    el texto a medida que el modelo lo produce (streaming).

    Esto mejora muchísimo la velocidad PERCIBIDA: el usuario ve la respuesta
    aparecer palabra por palabra en lugar de esperar a que termine.

    Cada línea que envía Ollama es un JSON con un fragmento en
    `message.content`. Vamos haciendo `yield` de cada fragmento.
    """
    url = _build_chat_url()
    headers = _build_headers()
    payload = _build_payload(system_prompt, user_prompt, stream=True)

    try:
        with requests.post(
            url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT, stream=True
        ) as response:
            if response.status_code != 200:
                raise OllamaError(
                    f"Ollama respondió con error HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )

            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    continue

                message = data.get("message")
                if isinstance(message, dict):
                    chunk = message.get("content") or ""
                    if chunk:
                        yield chunk

                if data.get("done"):
                    break
    except requests.RequestException as exc:
        raise OllamaError(f"No se pudo conectar con Ollama: {exc}") from exc
