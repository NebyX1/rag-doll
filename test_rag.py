"""test_rag.py · Prueba el RAG completo (embeddings + Qdrant)."""
from __future__ import annotations
import sys
from giana.retriever import retrieve_context


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    queries = [
        "¿Qué lugares con agua puedo visitar?",
        "¿Dónde puedo acampar cerca de Minas?",
        "¿Cómo llego al Cerro Arequita?",
    ]
    for q in queries:
        print(f"\n=== {q}")
        docs, ctx = retrieve_context(q)
        print(f"docs: {len(docs)}")
        for d in docs:
            print(f"  score={d['score']:.3f} | {d['source']}")
        if docs:
            print(f"contexto (primeros 200): {ctx[:200]!r}")


if __name__ == "__main__":
    main()