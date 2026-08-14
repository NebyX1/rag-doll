"""test_llm_latency.py · A/B test de latencia LLM en Featherless.

Compara Qwen2.5-3B-Instruct vs Qwen2.5-1.5B-Instruct (y opcionalmente
Llama-3.2-3B-Instruct) usando la misma consulta, 3 ejecuciones por modelo.

Muestra mediana de TTFT y total. No imprime prompts ni secretos.

Uso:
    python test_llm_latency.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from typing import Any

import requests

from giana.ai_client_config import _build_chat_url, _build_headers, _parse_stream_event
from giana.config import settings

QUERY = "Decime dos lugares con agua para visitar en Lavalleja. Respondé en tres frases."

MODELS = [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]

RUNS = 3


def _measure(model: str, query: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": "Sos GIANA, asistente de viajes del Geoparque Manantiales Serranos. Respondé breve en español."},
        {"role": "user", "content": query},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 450,
        "stream": True,
    }
    started = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    with requests.post(
        _build_chat_url(),
        headers=_build_headers(),
        json=payload,
        timeout=120,
        stream=True,
    ) as response:
        status = response.status_code
        response.raise_for_status()
        for raw in response.iter_lines(decode_unicode=False):
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            event, is_done = _parse_stream_event(line)
            if is_done:
                break
            if event is None:
                continue
            choices = event.get("choices", [])
            delta = choices[0].get("delta", {}) if choices else {}
            chunk = delta.get("content") or ""
            if chunk:
                if ttft is None:
                    ttft = time.perf_counter() - started
                content_parts.append(chunk)
    total = time.perf_counter() - started
    answer = "".join(content_parts).strip()
    return {
        "status": status,
        "ttft": ttft or 0.0,
        "total": total,
        "chars": len(answer),
        "answer_preview": answer[:150],
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 70)
    print(" LLM LATENCY A/B TEST")
    print("=" * 70)
    print(f"Query: {QUERY}")
    print(f"Runs per model: {RUNS}")
    print()

    results: dict[str, list[dict[str, Any]]] = {}
    for model in MODELS:
        print(f"--- {model} ---")
        runs: list[dict[str, Any]] = []
        for i in range(RUNS):
            try:
                result = _measure(model, QUERY)
                runs.append(result)
                print(f"  run {i+1}: TTFT={result['ttft']:.3f}s total={result['total']:.3f}s chars={result['chars']}")
            except Exception as exc:
                print(f"  run {i+1}: ERROR {exc}")
                runs.append({"status": 0, "ttft": 0, "total": 0, "chars": 0, "answer_preview": ""})
        results[model] = runs
        print()

    print("=" * 70)
    print(" MEDIANAS")
    print("=" * 70)
    for model, runs in results.items():
        valid = [r for r in runs if r.get("status") == 200 and r["ttft"] > 0]
        if not valid:
            print(f"  {model}: SIN DATOS VALIDOS")
            continue
        ttfts = [r["ttft"] for r in valid]
        totals = [r["total"] for r in valid]
        chars = [r["chars"] for r in valid]
        print(f"  {model}:")
        print(f"    TTFT mediana  = {statistics.median(ttfts):.3f}s")
        print(f"    Total mediana = {statistics.median(totals):.3f}s")
        print(f"    Chars mediana = {statistics.median(chars)}")
        print(f"    Preview       = {valid[0]['answer_preview'][:100]}")
        print()


if __name__ == "__main__":
    main()