"""Cliente Speech-to-Text (STT) de GIANA para Featherless AI.

Usa Gemma 4 E2B mediante Chat Completions con contenido multimodal (input_audio).
No envía el audio a Nemotron; solo lo transcribe y devuelve texto.
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from typing import Any

import requests

from giana.ai_client_config import AIClientError, _base_url, _build_headers
from giana.config import settings

logger = logging.getLogger(__name__)

STT_PROMPT = (
    "Transcribí exactamente este audio en español.\n"
    "Devolvé únicamente la transcripción.\n"
    "No expliques nada.\n"
    "No respondas al contenido."
)


class STTClientError(Exception):
    """Error seguro para fallos del proveedor de transcripción de voz."""

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class STTResult:
    text: str
    model: str
    elapsed: float


def _build_stt_payload(audio_base64: str) -> dict[str, Any]:
    if not settings.featherless_model_stt:
        raise STTClientError("Falta FEATHERLESS_MODEL_STT en la configuración.")
    return {
        "model": settings.featherless_model_stt,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": STT_PROMPT},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_base64, "format": "wav"},
                    },
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 512,
    }


def _provider_error(response: requests.Response) -> STTClientError:
    response.encoding = "utf-8"
    message = "El servicio de transcripción devolvió un error."
    code: str | None = None
    try:
        body = response.json()
        error = body.get("error", body) if isinstance(body, dict) else {}
        if isinstance(error, dict):
            message = str(error.get("message") or message)[:500]
            code_value = error.get("code")
            code = str(code_value) if code_value else None
    except ValueError:
        pass
    return STTClientError(message, code=code, status_code=response.status_code)


def transcribe_audio(audio_bytes: bytes) -> STTResult:
    """Transcribe audio WAV a texto mediante Featherless (Gemma 4 E2B)."""
    if not audio_bytes:
        raise STTClientError("No hay audio para transcribir.")
    if not settings.featherless_model_stt:
        raise STTClientError("Falta FEATHERLESS_MODEL_STT en la configuración.")

    audio_base64 = base64.b64encode(audio_bytes).decode("ascii")
    try:
        response = requests.post(
            f"{_base_url()}/chat/completions",
            headers=_build_headers(),
            json=_build_stt_payload(audio_base64),
            timeout=settings.featherless_stt_timeout_seconds,
        )
    except AIClientError as exc:
        raise STTClientError(str(exc)) from exc
    except requests.RequestException as exc:
        raise STTClientError(
            f"No se pudo conectar con el servicio de transcripción ({type(exc).__name__})."
        ) from exc

    logger.info(
        "[STT] model=%s status=%s bytes=%s elapsed=%.2fs",
        settings.featherless_model_stt,
        response.status_code,
        len(response.content),
        response.elapsed.total_seconds(),
    )
    if response.status_code != 200:
        raise _provider_error(response)

    try:
        data = response.json()
    except ValueError as exc:
        raise STTClientError("El servicio de transcripción devolvió JSON inválido.") from exc

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise STTClientError("El servicio de transcripción no devolvió texto.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise STTClientError("El servicio de transcripción no devolvió texto.")

    return STTResult(
        text=content.strip(),
        model=settings.featherless_model_stt,
        elapsed=response.elapsed.total_seconds(),
    )