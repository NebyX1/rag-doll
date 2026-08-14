"""benchmark_qdrant.py · Mide latencia real de Qdrant sin embeddings.

Carga un vector query 1024 ya calculado y ejecuta 100 búsquedas Qdrant.
Muestra min, median, p95, max.

Uso:
    python benchmark_qdrant.py
"""

from __future__ import annotations

import statistics
import sys
import time

from giana.config import settings
from giana.embeddings import embed_query
from giana.qdrant_store import get_qdrant_client

RUNS = 100
WARMUP = 5


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 60)
    print(" QDRANT BENCHMARK (query aislada, sin embeddings)")
    print("=" * 60)
    print(f"Colección: {settings.qdrant_collection}")
    print(f"Runs: {RUNS} (warmup: {WARMUP})")

    # Pre-calcular un vector query real.
    print("\nGenerando vector query de prueba...")
    vector = embed_query("lugares con agua para visitar en Lavalleja")
    print(f"Vector dimension: {len(vector)}")

    client = get_qdrant_client()
    collection = settings.qdrant_collection

    # Warmup.
    print(f"\nWarmup ({WARMUP} runs)...")
    for _ in range(WARMUP):
        client.query_points(
            collection_name=collection,
            query=vector,
            limit=settings.TOP_K,
            with_payload=True,
        )

    # Benchmark real.
    print(f"\nBenchmark ({RUNS} runs)...")
    times: list[float] = []
    for i in range(RUNS):
        started = time.perf_counter()
        client.query_points(
            collection_name=collection,
            query=vector,
            limit=settings.TOP_K,
            with_payload=True,
        )
        elapsed = time.perf_counter() - started
        times.append(elapsed * 1000)  # ms

    times.sort()
    min_t = times[0]
    median_t = statistics.median(times)
    p95_t = times[int(len(times) * 0.95)]
    max_t = times[-1]

    print(f"\n{'metric':<20} {'value':>10}")
    print("-" * 32)
    print(f"{'min':<20} {min_t:>8.2f} ms")
    print(f"{'median':<20} {median_t:>8.2f} ms")
    print(f"{'p95':<20} {p95_t:>8.2f} ms")
    print(f"{'max':<20} {max_t:>8.2f} ms")
    print()
    print("QDRANT OK")


if __name__ == "__main__":
    main()