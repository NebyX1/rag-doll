"""Prueba follow-up con memoria breve + retrieval contextual + Gemma."""

from giana.voice_pipeline import run_text_pipeline

history = [
    {"role": "user", "content": "Quiero visitar lugares con agua cerca de Minas."},
    {
        "role": "assistant",
        "content": "Podés considerar el Salto del Penitente, Villa Serrana y el Cerro Arequita.",
    },
]
answer, metrics = run_text_pipeline(
    "¿Y cuál de esos sirve mejor para ir con niños?",
    conversation_history=history,
    response_mode="text",
)

print(f"retrieved_docs={len(metrics.retrieved_docs)}")
print(f"embedding_elapsed={metrics.embedding_elapsed:.3f}s")
print(f"qdrant_elapsed={metrics.qdrant_elapsed:.3f}s")
print(f"llm_ttft={metrics.llm_ttft:.3f}s")
print(f"llm_total={metrics.llm_total:.3f}s")
print(f"followup_rag={'PASS' if metrics.retrieved_docs and answer else 'FAIL'}")
print(f"answer={answer}")
