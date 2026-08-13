"""test_embedding_local.py · Prueba Qwen3-Embedding local en CUDA.

Genera embeddings para tres frases y comprueba que las dos semánticamente
cercanas (sobre el geoparque) tengan mayor similitud que la tercera (out of domain).

Muestra: dimensión, norma, similitudes coseno, elapsed, VRAM.
"""

from __future__ import annotations

import platform
import sys
import time

import numpy as np
import torch

from giana.config import settings
from giana.embeddings import embed_query, warmup_embeddings
from giana.gpu_runtime import get_gpu_info, log_vram, require_cuda


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _section("EMBEDDING LOCAL · Qwen3-Embedding")
    print(f"Python      : {platform.python_version()}")
    print(f"Model       : {settings.embedding_model}")
    print(f"Dimensions  : {settings.embedding_dimensions}")
    print(f"Batch size  : {settings.embedding_batch_size}")
    print(f"Max length  : {settings.embedding_max_length}")

    info = require_cuda()
    print(f"Device      : {info.device_name}")
    print(f"VRAM total  : {info.vram_total_bytes / (1024**3):.2f} GiB")

    _section("WARMUP")
    started = time.perf_counter()
    warmup_embeddings()
    print(f"Warmup: {time.perf_counter() - started:.2f}s")
    log_vram("after warmup")

    texts = [
        "Cerro Arequita",
        "Quiero visitar un cerro cerca de Minas.",
        "Cuál es la capital de Japón",
    ]

    _section("EMBEDDINGS")
    started = time.perf_counter()
    vecs = [embed_query(t) for t in texts]
    elapsed = time.perf_counter() - started

    for i, (t, v) in enumerate(zip(texts, vecs), start=1):
        v_arr = np.asarray(v, dtype=np.float32)
        norm = float(np.linalg.norm(v_arr))
        print(f"\n[{i}] {t!r}")
        print(f"    dim  : {len(v)}")
        print(f"    norm : {norm:.6f}")
        print(f"    first5: {v[:5]}")
    print(f"\nElapsed total: {elapsed:.3f} s")

    _section("SIMILITUDES")
    sim_01 = cosine(vecs[0], vecs[1])
    sim_02 = cosine(vecs[0], vecs[2])
    sim_12 = cosine(vecs[1], vecs[2])
    print(f"cosine(0 Cerro Arequita, 1 cerro cerca Minas) = {sim_01:.4f}   <- deberia ser alto")
    print(f"cosine(0 Cerro Arequita, 2 capital Japón)     = {sim_02:.4f}   <- deberia ser bajo")
    print(f"cosine(1 cerro cerca Minas, 2 capital Japón)   = {sim_12:.4f}   <- deberia ser bajo")

    _section("VRAM FINAL")
    usage = log_vram("final")
    print(f"VRAM alloc    : {usage['allocated_mib']:.1f} MiB")
    print(f"VRAM reserved : {usage['reserved_mib']:.1f} MiB")

    _section("FINAL")
    print(f"Model        : {settings.embedding_model}")
    print(f"Dimensions   : {len(vecs[0])}")
    print(f"Device       : {info.device_name}")
    print(f"Elapsed      : {elapsed:.3f} s")
    ok = sim_01 > sim_02 and sim_01 > sim_12
    print(f"Semantic OK  : {'YES' if ok else 'NO'}")
    print("EMBEDDING OK" if ok else "EMBEDDING CHECK FAILED")


if __name__ == "__main__":
    main()