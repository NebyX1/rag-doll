"""test_tts_local.py · Prueba TTS local con Kokoro-82M en CUDA.

Genera audio español con la voz ef_dora y guarda test_kokoro.wav para
inspección manual. Muestra elapsed, audio duration, RTF, device, VRAM.
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import torch

from giana.config import settings
from giana.gpu_runtime import get_gpu_info, log_vram, require_cuda
from giana.tts_local import TTSLocalError, generate_speech, warmup_tts

SAMPLE_TEXT = (
    "Hola, soy GIANA. Ahora mi voz se genera localmente usando la tarjeta gráfica."
)
OUTPUT_FILE = "test_kokoro.wav"


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _section("TTS LOCAL · Kokoro-82M")
    print(f"Python      : {platform.python_version()}")
    print(f"Model       : {settings.tts_model}")
    print(f"Voice       : {settings.tts_voice}")
    print(f"Language    : {settings.tts_language}")
    print(f"Speed       : {settings.tts_speed}")

    info = require_cuda()
    print(f"Device      : {info.device_name}")
    print(f"VRAM total  : {info.vram_total_bytes / (1024**3):.2f} GiB")

    _section("WARMUP")
    started = time.perf_counter()
    warmup_tts()
    print(f"Warmup: {time.perf_counter() - started:.2f}s")
    log_vram("after warmup")

    _section("GENERACIÓN")
    print(f"Text: {SAMPLE_TEXT}")
    try:
        result = generate_speech(SAMPLE_TEXT)
    except TTSLocalError as exc:
        print(f"\nError: {exc}")
        sys.exit(1)

    out_path = Path(OUTPUT_FILE)
    out_path.write_bytes(result.audio)
    print(f"Saved: {out_path.name} ({len(result.audio)} bytes)")
    print(f"Sample rate: {result.sample_rate}")
    print(f"Audio duration: {result.duration:.2f} s")
    print(f"Elapsed: {result.elapsed:.3f} s")
    print(f"RTF: {result.rtf:.3f}")
    print(f"Voice: {result.voice}")

    _section("VRAM FINAL")
    usage = log_vram("final")
    print(f"VRAM alloc    : {usage['allocated_mib']:.1f} MiB")
    print(f"VRAM reserved : {usage['reserved_mib']:.1f} MiB")

    _section("FINAL")
    print(f"Model         : {settings.tts_model}")
    print(f"Voice         : {result.voice}")
    print(f"Device        : {info.device_name}")
    print(f"Elapsed       : {result.elapsed:.3f} s")
    print(f"Audio duration: {result.duration:.2f} s")
    print(f"RTF           : {result.rtf:.3f}")
    print(f"Output        : {out_path.name}")
    print(f"VRAM alloc    : {usage['allocated_mib']:.1f} MiB")
    print("TTS OK" if result.audio else "TTS FAILED")


if __name__ == "__main__":
    main()