"""test_stt_local.py · Prueba STT local con Parakeet TDT en CUDA.

Uso:
    python test_stt_local.py ruta/al/audio.wav
    python test_stt_local.py   (usa un sample temporal generado si existe)

Muestra:
    modelo, device, dtype, audio duration, transcription, elapsed, RTF, VRAM.
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import torch

from giana.config import settings
from giana.gpu_runtime import get_gpu_info, log_vram, require_cuda
from giana.stt_local import STTLocalError, transcribe_audio, warmup_stt


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _section("STT LOCAL · Parakeet TDT")
    print(f"Python      : {platform.python_version()}")
    print(f"Model       : {settings.stt_model}")
    print(f"Language    : {settings.stt_language}")
    print(f"Sample rate : {settings.stt_sample_rate}")
    print(f"dtype       : {settings.stt_dtype}")

    info = require_cuda()
    print(f"Device      : {info.device_name}")
    print(f"VRAM total  : {info.vram_total_bytes / (1024**3):.2f} GiB")
    print(f"Compute     : {info.compute_capability[0]}.{info.compute_capability[1]}")

    if len(sys.argv) < 2:
        print("\nUso: python test_stt_local.py <archivo.wav>")
        sys.exit(1)

    audio_path = Path(sys.argv[1])
    if not audio_path.is_file():
        print(f"\nArchivo no encontrado: {audio_path}")
        sys.exit(1)

    audio_bytes = audio_path.read_bytes()
    print(f"Audio file  : {audio_path.name} ({len(audio_bytes)} bytes)")

    _section("WARMUP")
    started = time.perf_counter()
    warmup_stt()
    print(f"Warmup: {time.perf_counter() - started:.2f}s")

    log_vram("after warmup")

    _section("TRANSCRIPCIÓN")
    try:
        result = transcribe_audio(audio_bytes)
    except STTLocalError as exc:
        print(f"\nError: {exc}")
        sys.exit(1)

    print(f"Transcription : {result.text}")
    print(f"Audio duration: {result.audio_duration:.2f} s")
    print(f"Elapsed       : {result.elapsed:.3f} s")
    print(f"RTF           : {result.rtf:.3f}")

    _section("VRAM FINAL")
    log_vram("after transcription")

    _section("FINAL")
    print(f"Model         : {settings.stt_model}")
    print(f"Device        : {info.device_name}")
    print(f"dtype         : {settings.stt_dtype}")
    print(f"Audio test    : {audio_path.name}")
    print(f"Transcription : {result.text}")
    print(f"Elapsed       : {result.elapsed:.3f} s")
    print(f"RTF           : {result.rtf:.3f}")
    usage = log_vram("final")
    print(f"VRAM alloc    : {usage['allocated_mib']:.1f} MiB")
    print(f"VRAM reserved : {usage['reserved_mib']:.1f} MiB")
    print("STT OK" if result.text.strip() else "STT EMPTY")


if __name__ == "__main__":
    main()