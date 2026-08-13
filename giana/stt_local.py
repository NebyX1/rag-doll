"""stt_local.py · STT local con NVIDIA Parakeet TDT 0.6B v3 en CUDA.

Pipeline:
    audio_bytes (WAV mono 16 kHz)
        -> numpy float32
        -> AutoProcessor
        -> CUDA
        -> AutoModelForTDT.generate
        -> processor.decode
        -> texto

Decisiones:
- Se usa la integración HuggingFace Transformers (AutoModelForTDT) en lugar del
  framework NVIDIA NeMo completo, para mantener el entorno más pequeño en
  Windows. `AutoModelForTDT` está disponible en transformers>=4.52 (versión
  instalada: 5.15.0).
- dtype: float16 si está soportado; si hay problemas numéricos, cambiar
  STT_DTYPE=auto en .env.
- El modelo se cachea con @lru_cache para residencia en VRAM (modo "all").
- No se normaliza la transcripción: se preservan tildes, ñ, signos.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from giana.config import settings
from giana.gpu_runtime import device, log_vram, require_cuda

logger = logging.getLogger(__name__)


class STTLocalError(RuntimeError):
    """Error del STT local."""


@dataclass(frozen=True)
class STTResult:
    text: str
    elapsed: float
    audio_duration: float
    rtf: float


@dataclass
class _LoadedSTT:
    processor: Any
    model: Any
    device: torch.device
    dtype: torch.dtype
    model_name: str


def _resolve_dtype() -> torch.dtype:
    requested = settings.stt_dtype.lower()
    if requested in {"float16", "fp16", "half"}:
        return torch.float16
    if requested in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if requested in {"float32", "fp32", "float"}:
        return torch.float32
    # "auto" -> dejamos que transformers elija.
    return torch.float16  # Parakeet soporta fp16 bien en Ampere+ (RTX 3050 = sm_86)


@lru_cache(maxsize=1)
def _load_stt() -> _LoadedSTT:
    """Carga Parakeet una sola vez y lo mantiene en GPU (residencia)."""
    require_cuda()
    from transformers import AutoModelForTDT, AutoProcessor

    dev = device()
    dtype = _resolve_dtype()
    model_name = settings.stt_model

    logger.info("[STT] Cargando %s en %s (%s)...", model_name, dev, dtype)
    log_vram("before STT load")
    started = time.perf_counter()

    processor = AutoProcessor.from_pretrained(model_name)
    try:
        model = AutoModelForTDT.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=str(dev),
        )
    except TypeError:
        # Algunas versiones usan torch_dtype en vez de dtype.
        model = AutoModelForTDT.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=str(dev),
        )
    model.eval()
    elapsed = time.perf_counter() - started
    log_vram("after STT load")
    logger.info("[STT] Cargado en %.2fs", elapsed)

    return _LoadedSTT(processor=processor, model=model, device=dev, dtype=dtype, model_name=model_name)


def warmup_stt() -> None:
    """Calienta el modelo con audio sintético de 1 s."""
    loaded = _load_stt()
    sr = settings.stt_sample_rate
    dummy = np.zeros(sr, dtype=np.float32)
    with torch.inference_mode():
        inputs = loaded.processor(dummy, sampling_rate=sr, return_tensors="pt")
        inputs = {k: v.to(loaded.device, dtype=loaded.dtype) if v.is_floating_point() else v.to(loaded.device) for k, v in inputs.items()}
        _ = loaded.model.generate(**inputs, max_new_tokens=8)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    logger.info("[STT] warmup OK")


def is_silent(audio: np.ndarray, threshold: float = 0.01) -> bool:
    """Detecta silencio por RMS. Threshold conservador para float32."""
    if audio.size == 0:
        return True
    rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
    return rms < threshold


def _wav_bytes_to_float32(audio_bytes: bytes, target_sr: int) -> np.ndarray:
    """Decodifica WAV (mono 16-bit 16 kHz) a float32 normalizado en [-1, 1]."""
    try:
        import io

        import soundfile as sf
    except ImportError as exc:
        raise STTLocalError(
            "Falta soundfile. Instalalo con: pip install soundfile"
        ) from exc

    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        # Parakeet espera 16 kHz. El grabador ya entrega 16 kHz, pero por si acaso.
        try:
            import librosa

            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        except ImportError as exc:
            raise STTLocalError(
                "Audio con sample rate distinto a 16000 y librosa no está disponible."
            ) from exc
    return data.astype(np.float32)


def transcribe_audio(audio, sample_rate: int | None = None) -> STTResult:
    """Transcribe audio WAV a texto con Parakeet en GPU.

    Parámetros:
        audio           : bytes WAV (mono 16 kHz) o numpy float32.
        sample_rate     : requerido solo si audio es numpy.

    Devuelve STTResult con text, elapsed, audio_duration, rtf.
    Lanza STTLocalError si no hay voz o el modelo falla.
    """
    if isinstance(audio, (bytes, bytearray)):
        audio_np = _wav_bytes_to_float32(bytes(audio), settings.stt_sample_rate)
    elif isinstance(audio, np.ndarray):
        audio_np = audio.astype(np.float32)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)
    else:
        raise STTLocalError(f"Tipo de audio no soportado: {type(audio)}")

    sr = sample_rate or settings.stt_sample_rate
    if sr != settings.stt_sample_rate:
        try:
            import librosa

            audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=settings.stt_sample_rate)
        except ImportError as exc:
            raise STTLocalError("Resample requiere librosa.") from exc
    sr = settings.stt_sample_rate

    if is_silent(audio_np):
        raise STTLocalError("No detecté voz en la grabación.")

    loaded = _load_stt()
    started = time.perf_counter()
    with torch.inference_mode():
        inputs = loaded.processor(audio_np, sampling_rate=sr, return_tensors="pt")
        inputs = {k: v.to(loaded.device, dtype=loaded.dtype) if v.is_floating_point() else v.to(loaded.device) for k, v in inputs.items()}
        generated = loaded.model.generate(**inputs, max_new_tokens=256)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    text = loaded.processor.decode(generated[0], skip_special_tokens=True)
    if isinstance(text, list):
        text = text[0] if text else ""
    elapsed = time.perf_counter() - started

    audio_duration = len(audio_np) / sr
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
    logger.info(
        "[STT] audio=%.2fs | stt=%.3fs | rtf=%.3f | text=%r",
        audio_duration,
        elapsed,
        rtf,
        text[:120],
    )
    return STTResult(text=text.strip(), elapsed=elapsed, audio_duration=audio_duration, rtf=rtf)