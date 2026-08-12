"""Cliente Text-to-Speech de GIANA para Featherless AI."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import requests

from giana.ai_client_config import AIClientError, _base_url, _build_headers, validate_model_availability
from giana.config import settings

logger = logging.getLogger(__name__)


class TTSClientError(Exception):
    """Error seguro para fallos del proveedor de síntesis de voz."""

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class TTSResult:
    """Audio devuelto por Featherless junto a sus metadatos de transporte."""

    audio: bytes
    content_type: str
    format: str
    model: str
    voice: str


def prepare_text_for_speech(text: str) -> str:
    """Elimina solo marcas Markdown visuales sin cambiar el contenido hablado."""
    prepared = (text or "").strip()
    prepared = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", prepared)
    prepared = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", prepared)
    prepared = re.sub(r"(?m)^\s*[-*+]\s+", "", prepared)
    prepared = re.sub(r"`([^`]+)`", r"\1", prepared)
    prepared = prepared.replace("**", "").replace("__", "")
    prepared = re.sub(r"https?://\S+", "", prepared)
    return re.sub(r"\n{3,}", "\n\n", prepared)


@lru_cache(maxsize=1)
def get_tts_status() -> dict[str, Any]:
    """Valida una vez el modelo TTS sin bloquear la aplicación si falla la red."""
    status: dict[str, Any] = {
        "enabled": settings.tts_enabled,
        "api_documented": True,
        "reference_audio_available": settings.tts_reference_audio_path.is_file(),
        "reference_text_available": settings.tts_reference_text_path.is_file(),
        "reason": None,
    }
    if not settings.tts_enabled:
        status["reason"] = "El modo Voz está desactivado mediante TTS_ENABLED."
        return status
    if not settings.featherless_model_tts:
        status["reason"] = "Falta FEATHERLESS_MODEL_TTS en la configuración."
        return status

    model_status = validate_model_availability(settings.featherless_model_tts)
    status["model"] = model_status
    details = model_status.get("details", {})
    output_modalities = details.get("output_modalities", []) if isinstance(details, dict) else []
    status["audio_output"] = "audio" in output_modalities
    return status


def _audio_format(content_type: str, audio: bytes) -> str:
    lowered = content_type.lower()
    if audio.startswith(b"RIFF") and audio[8:12] == b"WAVE":
        return "wav"
    if audio.startswith(b"ID3") or audio[:2] == b"\xff\xfb" or "audio/mpeg" in lowered:
        return "mp3"
    if audio.startswith(b"OggS") or "audio/ogg" in lowered:
        return "ogg"
    if audio.startswith(b"fLaC") or "audio/flac" in lowered:
        return "flac"
    return "bin"


def _playback_content_type(content_type: str, audio_format: str) -> str:
    if content_type and content_type != "application/octet-stream":
        return content_type
    return {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "ogg": "audio/ogg",
        "flac": "audio/flac",
    }.get(audio_format, content_type or "application/octet-stream")


def _provider_error(response: requests.Response) -> TTSClientError:
    response.encoding = "utf-8"
    message = "El servicio de voz devolvió un error."
    code: str | None = None
    try:
        body = response.json()
        error = body.get("error", body) if isinstance(body, dict) else {}
        if isinstance(error, dict):
            message = str(error.get("message") or message)[:500]
            code_value = error.get("code")
            code = str(code_value) if code_value else None
            allowed_voices = error.get("allowed_voices") or error.get("voices")
            if isinstance(allowed_voices, list):
                logger.warning("[TTS] allowed_voices=%s", allowed_voices)
    except ValueError:
        pass
    return TTSClientError(message, code=code, status_code=response.status_code)


def _generate_speech_request(
    speech_text: str,
    model: str,
    voice: str,
) -> TTSResult:
    """Hace la petición real a /audio/speech con modelo y voz indicados."""
    try:
        endpoint = f"{_base_url()}/audio/speech"
        response = requests.post(
            endpoint,
            headers=_build_headers(),
            json={
                "model": model,
                "input": speech_text,
                "voice": voice,
            },
            timeout=settings.tts_timeout_seconds,
        )
    except AIClientError as exc:
        raise TTSClientError(str(exc)) from exc
    except requests.RequestException as exc:
        raise TTSClientError(
            f"No se pudo conectar con el servicio de voz ({type(exc).__name__})."
        ) from exc

    content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    logger.info(
        "[TTS] model=%s voice=%s endpoint=/audio/speech status=%s content_type=%s bytes=%s elapsed=%.2fs",
        model,
        voice,
        response.status_code,
        content_type or "unknown",
        len(response.content),
        response.elapsed.total_seconds(),
    )
    if response.status_code != 200:
        raise _provider_error(response)
    if not response.content:
        raise TTSClientError("El servicio de voz respondió sin audio.", status_code=200)
    if "json" in content_type or response.content.lstrip().startswith((b"{", b"[")):
        try:
            message = json.dumps(response.json(), ensure_ascii=False)[:500]
        except ValueError:
            message = "El servicio de voz devolvió JSON en lugar de audio."
        raise TTSClientError(message, status_code=200)
    audio_format = _audio_format(content_type, response.content)
    if not (content_type.startswith("audio/") or content_type == "application/octet-stream") and audio_format == "bin":
        raise TTSClientError(
            f"El servicio de voz devolvió un tipo no compatible: {content_type or 'desconocido'}.",
            status_code=200,
        )

    return TTSResult(
        audio=response.content,
        content_type=_playback_content_type(content_type, audio_format),
        format=audio_format,
        model=model,
        voice=voice,
    )


def generate_speech(text: str, voice: str | None = None) -> TTSResult:
    """Genera audio mediante POST /v1/audio/speech de Featherless.

    Intenta primero el modelo TTS configurado. Si falla por capacidad, voz
    inválida o error temporal, intenta el modelo de respaldo si existe.
    """
    if not settings.tts_enabled:
        raise TTSClientError("El modo Voz está desactivado mediante TTS_ENABLED.")
    if not settings.featherless_model_tts:
        raise TTSClientError("Falta FEATHERLESS_MODEL_TTS en la configuración.")

    speech_text = prepare_text_for_speech(text)
    if not speech_text:
        raise TTSClientError("No hay texto para convertir en voz.")
    selected_voice = (voice if voice is not None else settings.featherless_tts_voice).strip()
    if not selected_voice:
        selected_voice = "af_heart"

    try:
        return _generate_speech_request(speech_text, settings.featherless_model_tts, selected_voice)
    except TTSClientError as exc:
        fallback = settings.featherless_model_tts_fallback if hasattr(settings, "featherless_model_tts_fallback") else None
        if not fallback or not fallback.strip():
            raise
        logger.warning("[TTS] Modelo principal fallo (%s), usando fallback %s", exc.code, fallback)
        # El fallback puede usar voces diferentes; usar Serena como voz segura
        # si el modelo principal era Kokoro (cuyas voces no existen en Qwen3-TTS).
        fallback_voice = "Serena" if "Kokoro" in settings.featherless_model_tts else selected_voice
        return _generate_speech_request(speech_text, fallback, fallback_voice)
