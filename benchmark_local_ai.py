"""benchmark_local_ai.py · Benchmark de los modelos locales en GPU.

Ejecuta 5 iteraciones de STT, Embedding y TTS (descartando la primera como
warmup) y reporta la mediana de cada fase, así como la VRAM peak.

Uso:
    python benchmark_local_ai.py [audio.wav]

Si no se pasa un audio, se genera uno sintético corto con edge-tts+ffmpeg
solo para el benchmark (no forma parte de la arquitectura).
"""

from __future__ import annotations

import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from giana.config import settings
from giana.gpu_runtime import get_gpu_info, log_vram, require_cuda
from giana.stt_local import transcribe_audio, warmup_stt
from giana.embeddings import embed_query, warmup_embeddings
from giana.tts_local import generate_speech, warmup_tts

ITERATIONS = 5
BENCH_TEXT = "Hola, soy GIANA. Esta es una prueba de voz en español para el geoparque."


def _section(t: str) -> None:
    print("\n" + "=" * 60)
    print(f" {t}")
    print("=" * 60)


def _ensure_bench_audio() -> Path:
    """Devuelve un WAV de prueba. Si no se pasa por CLI, genera uno sintético."""
    if len(sys.argv) >= 2 and Path(sys.argv[1]).is_file():
        return Path(sys.argv[1])
    tmp = Path("C:/Users/black/AppData/Local/Temp/opencode/bench_input.wav")
    if tmp.is_file():
        return tmp
    try:
        import asyncio

        import edge_tts

        mp3 = tmp.with_suffix(".mp3")
        asyncio.run(edge_tts.Communicate(BENCH_TEXT, voice="es-UY-ValentinaNeural").save(str(mp3)))
        ff = r"C:\Users\black\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe"
        subprocess.run([ff, "-y", "-i", str(mp3), "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(tmp)],
                       capture_output=True, check=True)
    except Exception as exc:
        print(f"No pude generar audio de benchmark: {exc}")
        print("Pasá un WAV como argumento: python benchmark_local_ai.py audio.wav")
        sys.exit(1)
    return tmp


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _section("BENCHMARK LOCAL AI · GIANA")
    print(f"Python : {platform.python_version()}")
    info = require_cuda()
    print(f"GPU     : {info.device_name} ({info.vram_total_bytes/(1024**3):.1f} GiB)")
    print(f"Iteraciones: {ITERATIONS} (warmup descartado)")

    _section("WARMUP GENERAL")
    warmup_stt()
    warmup_embeddings()
    warmup_tts()
    log_vram("after all warmups")

    audio_path = _ensure_bench_audio()
    audio_bytes = audio_path.read_bytes()
    print(f"Audio: {audio_path.name} ({len(audio_bytes)} bytes)")

    stt_times, stt_rtfs = [], []
    emb_times = [],  # placeholder
    tts_times, tts_rtfs = [], []
    emb_times_list = []

    _section(f"EJECUTANDO {ITERATIONS + 1} ITERACIONES (1 warmup)")
    for i in range(ITERATIONS + 1):
        # STT
        t0 = time.perf_counter()
        stt_res = transcribe_audio(audio_bytes)
        stt_t = time.perf_counter() - t0
        # Embedding
        t0 = time.perf_counter()
        _ = embed_query("Cerro Arequita Geoparque Manantiales Serranos")
        emb_t = time.perf_counter() - t0
        # TTS
        t0 = time.perf_counter()
        tts_res = generate_speech(BENCH_TEXT)
        tts_t = time.perf_counter() - t0

        if i == 0:
            print(f"  [warmup] stt={stt_t:.3f} emb={emb_t:.3f} tts={tts_t:.3f}")
            continue
        stt_times.append(stt_t)
        stt_rtfs.append(stt_res.rtf)
        emb_times_list.append(emb_t)
        tts_times.append(tts_t)
        tts_rtfs.append(tts_res.rtf)
        print(f"  [{i}] stt={stt_t:.3f}s (rtf {stt_res.rtf:.3f}) | emb={emb_t:.3f}s | tts={tts_t:.3f}s (rtf {tts_res.rtf:.3f})")

    _section("RESULTADOS (mediana)")
    print(f"STT Parakeet  : {statistics.median(stt_times):.3f} s  (RTF {statistics.median(stt_rtfs):.3f})")
    print(f"Qwen3 Embed  : {statistics.median(emb_times_list):.3f} s")
    print(f"Kokoro TTS   : {statistics.median(tts_times):.3f} s  (RTF {statistics.median(tts_rtfs):.3f})")
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"VRAM peak    : {peak:.0f} MiB")
    print("BENCHMARK OK")


if __name__ == "__main__":
    main()