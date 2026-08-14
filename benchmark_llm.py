"""benchmark_llm.py · Compara latencia y calidad de 3 modelos LLM en Featherless.

Modelos:
    meta-llama/Llama-3.2-1B-Instruct
    Qwen/Qwen2.5-1.5B-Instruct
    Qwen/Qwen2.5-3B-Instruct

Usa 3 preguntas del dominio de GIANA con contexto RAG real.
3 runs por modelo (después de warmup). Muestra mediana de TTFT y total.

Uso:
    python benchmark_llm.py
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
from giana.conversation import build_chat_messages
from giana.embeddings import embed_query, warmup_embeddings
from giana.formatting import build_user_prompt
from giana.qdrant_store import search_similar
from giana.prompts import SYSTEM_PROMPT

MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
]

RUNS = 3

# Contexto RAG real recuperado una sola vez.
_RAG_CONTEXT = ""
_RAG_DOCS: list[dict] = []


def _get_rag_context(question: str) -> str:
    global _RAG_CONTEXT, _RAG_DOCS
    if _RAG_CONTEXT:
        return _RAG_CONTEXT
    from giana.formatting import format_context

    vec = embed_query(question)
    docs = search_similar(vec, top_k=settings.TOP_K, collection_name=settings.qdrant_collection)
    relevantes = [d for d in docs if d.get("score", 0.0) >= settings.SCORE_THRESHOLD]
    _RAG_DOCS = relevantes
    _RAG_CONTEXT = format_context(relevantes) if relevantes else ""
    return _RAG_CONTEXT


QUESTIONS = [
    "Decime brevemente qué es el Cerro Arequita.",
    "Quiero un lugar con agua para visitar con niños.",
    "¿Y cuál de esos queda más cerca de Minas?",
]


def _measure(model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 300,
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
        "answer": answer,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 70)
    print(" LLM BENCHMARK · 3 modelos x 3 preguntas x 3 runs")
    print("=" * 70)

    # Warmup embeddings para tener RAG context listo.
    print("\nWarmup embeddings...")
    warmup_embeddings()

    # Recuperar contexto RAG una sola vez (para pregunta 1).
    print("Recuperando contexto RAG...")
    _get_rag_context(QUESTIONS[0])
    print(f"Docs recuperados: {len(_RAG_DOCS)}")

    all_results: dict[str, dict[str, list[dict]]] = {}

    for model in MODELS:
        print(f"\n{'='*70}")
        print(f" {model}")
        print(f"{'='*70}")
        model_results: dict[str, list[dict]] = {}

        for qi, question in enumerate(QUESTIONS, start=1):
            print(f"\n  Pregunta {qi}: {question}")
            history = []
            if qi == 3 and len(model_results.get(QUESTIONS[1], [])) > 0:
                # Follow-up con historial de la pregunta 2.
                prev_answer = model_results[QUESTIONS[1]][0]["answer"] if model_results.get(QUESTIONS[1]) else ""
                history = [
                    {"role": "user", "content": QUESTIONS[1]},
                    {"role": "assistant", "content": prev_answer},
                ]

            context = _RAG_CONTEXT if qi <= 2 else _get_rag_context(question)
            user_prompt = build_user_prompt(question, context, response_mode="text")
            messages = build_chat_messages(SYSTEM_PROMPT, history, user_prompt)

            runs: list[dict] = []
            for run_i in range(RUNS):
                try:
                    result = _measure(model, messages)
                    runs.append(result)
                    print(f"    run {run_i+1}: TTFT={result['ttft']:.3f}s total={result['total']:.3f}s chars={result['chars']}")
                except Exception as exc:
                    print(f"    run {run_i+1}: ERROR {exc}")
                    runs.append({"status": 0, "ttft": 0, "total": 0, "chars": 0, "answer": ""})
            model_results[question] = runs

            # Mostrar preview de la primera respuesta.
            if runs and runs[0].get("answer"):
                print(f"    preview: {runs[0]['answer'][:150]}")

        all_results[model] = model_results

    # Resumen final.
    print(f"\n{'='*70}")
    print(" RESUMEN (medianas)")
    print(f"{'='*70}")
    print(f"{'Model':<35} {'TTFT':>8} {'Total':>8} {'Chars':>8}")
    print("-" * 65)
    for model, questions in all_results.items():
        all_ttfts = []
        all_totals = []
        all_chars = []
        for runs in questions.values():
            valid = [r for r in runs if r.get("status") == 200 and r["ttft"] > 0]
            if valid:
                all_ttfts.extend(r["ttft"] for r in valid)
                all_totals.extend(r["total"] for r in valid)
                all_chars.extend(r["chars"] for r in valid)
        if all_ttfts:
            print(f"{model:<35} {statistics.median(all_ttfts):>7.3f}s {statistics.median(all_totals):>7.3f}s {statistics.median(all_chars):>8}")
        else:
            print(f"{model:<35} {'N/A':>8} {'N/A':>8} {'N/A':>8}")

    # Quality check: follow-up understood.
    print(f"\n{'='*70}")
    print(" QUALITY CHECK")
    print(f"{'='*70}")
    for model, questions in all_results.items():
        followup_runs = questions.get(QUESTIONS[2], [])
        if followup_runs and followup_runs[0].get("answer"):
            answer = followup_runs[0]["answer"].lower()
            # Verificar si la respuesta menciona algo del contexto anterior.
            follows = any(word in answer for word in ["penitente", "arequita", "villa serrana", "niños", "familia", "agua"])
            print(f"  {model}: followup_understood={'PASS' if follows else 'FAIL'}")
            print(f"    answer: {followup_runs[0]['answer'][:200]}")


if __name__ == "__main__":
    main()