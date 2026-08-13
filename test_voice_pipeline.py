"""test_voice_pipeline.py · Pipeline completo de voz end-to-end.

Uso:
    python test_voice_pipeline.py ruta/al/audio.wav

Ejecuta:
    STT (Parakeet GPU)
    -> embedding (Qwen3 GPU)
    -> Qdrant (local)
    -> Gemma 4 E2B-it (Featherless cloud)
    -> Kokoro TTS (GPU)
    -> audio

Muestra tiempos individuales de cada fase y métricas VRAM.
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import torch

from giana.config import settings
from giana.gpu_runtime import get_gpu_info, log_vram, require_cuda
from giana.voice_pipeline import run_voice_pipeline


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _section("PIPELINE DE VOZ COMPLETO · GIANA")
    print(f"Python      : {platform.python_version()}")
    print(f"STT model    : {settings.stt_model}")
    print(f"Embedding    : {settings.embedding_model}")
    print(f"LLM          : {settings.featherless_model_base}")
    print(f"TTS model    : {settings.tts_model} (voice={settings.tts_voice})")
    print(f"Qdrant       : {settings.qdrant_collection}")

    info = require_cuda()
    print(f"Device       : {info.device_name}")
    print(f"VRAM total   : {info.vram_total_bytes / (1024**3):.2f} GiB")

    if len(sys.argv) < 2:
        print("\nUso: python test_voice_pipeline.py <archivo.wav>")
        sys.exit(1)

    audio_path = Path(sys.argv[1])
    if not audio_path.is_file():
        print(f"\nArchivo no encontrado: {audio_path}")
        sys.exit(1)

    audio_bytes = audio_path.read_bytes()
    print(f"Audio input  : {audio_path.name} ({len(audio_bytes)} bytes)")

    _section("EJECUTANDO PIPELINE")
    log_vram("before pipeline")
    tts_result, m = run_voice_pipeline(audio_bytes)
    log_vram("after pipeline")

    _section("RESULTADO")
    print(f"Transcription      : {m.transcription!r}")
    print(f"Answer             : {m.answer[:300]!r}{'...' if len(m.answer) > 300 else ''}")
    print(f"Retrieved docs     : {len(m.retrieved_docs)}")
    for d in m.retrieved_docs:
        print(f"  score={d['score']:.3f} | {d['source']}")
    if m.error:
        print(f"Error              : {m.error}")

    _section("TIEMPOS")
    print(f"Audio duration : {m.audio_duration:.2f} s")
    print(f"STT            : {m.stt_elapsed:.3f} s  (RTF {m.stt_rtf:.3f})")
    print(f"Embedding      : {m.embedding_elapsed:.3f} s")
    print(f"Qdrant         : {m.qdrant_elapsed:.3f} s")
    print(f"LLM TTFT       : {m.llm_ttft:.3f} s")
    print(f"LLM total      : {m.llm_total:.3f} s")
    print(f"TTS            : {m.tts_elapsed:.3f} s  (RTF {m.tts_rtf:.3f}, dur={m.tts_duration:.2f}s)")
    print(f"TOTAL          : {m.total_elapsed:.3f} s")
    print(f"VRAM peak      : {m.vram_peak_mib:.1f} MiB")

    if tts_result is not None:
        out = Path("test_pipeline_output.wav")
        out.write_bytes(tts_result.audio)
        print(f"Audio salida   : {out.name} ({len(tts_result.audio)} bytes)")

    _section("FINAL")
    print("PIPELINE OK" if tts_result is not None and m.error is None else "PIPELINE PARTIAL")


if __name__ == "__main__":
    main()
