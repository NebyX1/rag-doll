"""tts_local.py · TTS local con Kokoro-82M en CUDA.

Pipeline español:
    texto -> prepare_text_for_speech -> segmentación por frases
        -> KPipeline(lang_code='e', device='cuda')
        -> audio (torch.Tensor)
        -> BytesIO WAV

Decisiones:
- Modelo cargado una sola vez (cacheado con @lru_cache).
- Voz española inicial: ef_dora.
- lang_code='e' (español Kokoro).
- El texto se segmenta por frases/párrafos para mejorar la calidad.
- Audio en memoria (BytesIO), nunca archivos temporales.
- espeak-ng es necesario para la fonetización; si falta, se muestra error claro.
"""

from __future__ import annotations

import io
import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from giana.config import settings
from giana.gpu_runtime import device, log_vram, require_cuda

logger = logging.getLogger(__name__)


class TTSLocalError(RuntimeError):
    """Error del TTS local."""


@dataclass(frozen=True)
class LocalTTSResult:
    audio: bytes  # WAV mono 24 kHz (formato nativo de Kokoro)
    sample_rate: int
    duration: float
    elapsed: float
    rtf: float
    voice: str


# Voz española por defecto. Kokoro usa voces con prefijo de idioma.
DEFAULT_SPANISH_VOICE = "ef_dora"

# SR nativo de Kokoro-82M.
KOKORO_SAMPLE_RATE = 24000


def prepare_text_for_speech(text: str) -> str:
    """Limpia Markdown visual sin alterar el contenido hablado.

    Elimina: encabezados, negritas, cursivas, código inline, bullets,
    URLs, asteriscos. Preserva tildes, ñ, signos de puntuación, contenido.
    """
    prepared = (text or "").strip()
    if not prepared:
        return ""
    # Links [texto](url) -> texto
    prepared = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", prepared)
    # Encabezados Markdown
    prepared = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", prepared)
    # Bullets
    prepared = re.sub(r"(?m)^\s*[-*+]\s+", "", prepared)
    # Código inline
    prepared = re.sub(r"`([^`]+)`", r"\1", prepared)
    # Negritas/cursivas
    prepared = prepared.replace("**", "").replace("__", "")
    # URLs sueltas
    prepared = re.sub(r"https?://\S+", "", prepared)
    # Colapsar espacios en blanco
    prepared = re.sub(r"\n{3,}", "\n\n", prepared)
    prepared = re.sub(r"[ \t]{2,}", " ", prepared)
    return prepared.strip()


def _segment_text(text: str, max_chars: int = 200) -> list[str]:
    """Divide el texto en frases/párrafos moderados para Kokoro.

    No corta palabras. Objetivo: bloques de 100-200 "tokens" (caracteres)
    razonables. Si una frase es muy larga, se parte por comas/puntos y comas.
    """
    if not text:
        return []
    # Primero partir por párrafos.
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        # Partir por frases (. ! ? ¡ ¿) conservando el delimitador.
        sentences = re.split(r"(?<=[.!?])\s+", para)
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 <= max_chars:
                current = (current + " " + sent).strip() if current else sent
            else:
                if current:
                    chunks.append(current)
                # Si la frase sola es muy larga, partir por comas/punto y coma.
                if len(sent) > max_chars:
                    sub_parts = re.split(r"(?<=[,;:])\s+", sent)
                    buf = ""
                    for sp in sub_parts:
                        if len(buf) + len(sp) + 1 <= max_chars:
                            buf = (buf + " " + sp).strip() if buf else sp
                        else:
                            if buf:
                                chunks.append(buf)
                            buf = sp
                    if buf:
                        current = buf
                    else:
                        current = ""
                else:
                    current = sent
        if current:
            chunks.append(current)
    return chunks if chunks else [text]


@lru_cache(maxsize=1)
def _load_pipeline():
    """Carga el pipeline Kokoro una sola vez en GPU."""
    require_cuda()
    from kokoro import KPipeline

    dev = str(device())
    logger.info("[TTS] Cargando Kokoro-82M en %s (lang=%s)...", dev, settings.tts_language)
    log_vram("before TTS load")
    started = time.perf_counter()

    try:
        pipeline = KPipeline(
            lang_code=settings.tts_language,
            repo_id=settings.tts_model,
            device=dev,
        )
    except Exception as exc:
        # espeak-ng podría faltar en Windows.
        if "espeak" in str(exc).lower() or "phonem" in str(exc).lower():
            raise TTSLocalError(
                "Falta espeak-ng para la fonetización española. "
                "Instalalo: en Windows, descargar espeak-ng desde "
                "https://github.com/espeak-ng/espeak-ng/releases y agregarlo al PATH."
            ) from exc
        raise TTSLocalError(f"No se pudo cargar Kokoro: {exc}") from exc

    elapsed = time.perf_counter() - started
    log_vram("after TTS load")
    logger.info("[TTS] Kokoro cargado en %.2fs", elapsed)
    return pipeline


def warmup_tts() -> None:
    """Calienta el pipeline con una frase corta."""
    pipeline = _load_pipeline()
    _ = list(pipeline("Hola.", voice=settings.tts_voice, speed=settings.tts_speed))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    logger.info("[TTS] warmup OK")


def _tensor_to_wav_bytes(audio: torch.Tensor, sample_rate: int) -> bytes:
    """Convierte un tensor de audio float32 a bytes WAV mono 16-bit."""
    arr = audio.detach().cpu().float().numpy()
    # Clamping por seguridad.
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767).astype(np.int16)

    buf = io.BytesIO()
    try:
        import soundfile as sf

        sf.write(buf, pcm, sample_rate, format="WAV", subtype="PCM_16")
    except Exception:
        # Fallback manual WAV.
        import struct

        n = len(pcm)
        buf.write(b"RIFF")
        buf.write(struct.pack("<I", 36 + n * 2))
        buf.write(b"WAVE")
        buf.write(b"fmt ")
        buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
        buf.write(b"data")
        buf.write(struct.pack("<I", n * 2))
        buf.write(pcm.tobytes())
    return buf.getvalue()


def generate_speech(text: str, voice: str | None = None) -> LocalTTSResult:
    """Genera audio español con Kokoro en GPU.

    Devuelve LocalTTSResult con audio WAV en memoria.
    Lanza TTSLocalError si el texto está vacío o el modelo falla.
    """
    prepared = prepare_text_for_speech(text)
    if not prepared:
        raise TTSLocalError("No hay texto para convertir en voz.")

    selected_voice = (voice or settings.tts_voice).strip() or DEFAULT_SPANISH_VOICE
    segments = _segment_text(prepared)
    pipeline = _load_pipeline()

    started = time.perf_counter()
    audio_chunks: list[torch.Tensor] = []
    for seg in segments:
        for _g, _p, audio in pipeline(seg, voice=selected_voice, speed=settings.tts_speed):
            audio_chunks.append(audio)
    elapsed = time.perf_counter() - started

    if not audio_chunks:
        raise TTSLocalError("Kokoro no produjo audio.")

    full_audio = torch.cat(audio_chunks, dim=0)
    audio_np = full_audio.detach().cpu().float().numpy()
    duration = len(audio_np) / KOKORO_SAMPLE_RATE
    rtf = elapsed / duration if duration > 0 else 0.0
    wav_bytes = _tensor_to_wav_bytes(full_audio, KOKORO_SAMPLE_RATE)

    logger.info(
        "[TTS] segments=%d | audio=%.2fs | tts=%.3fs | rtf=%.3f | voice=%s",
        len(segments),
        duration,
        elapsed,
        rtf,
        selected_voice,
    )
    return LocalTTSResult(
        audio=wav_bytes,
        sample_rate=KOKORO_SAMPLE_RATE,
        duration=duration,
        elapsed=elapsed,
        rtf=rtf,
        voice=selected_voice,
    )