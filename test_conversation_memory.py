"""Pruebas de memoria canónica y follow-ups sin añadir otro LLM."""

from __future__ import annotations

import sys

from giana.ai_client_config import generate_answer
from giana.conversation import build_chat_messages, build_retrieval_query, history_for_llm

SYSTEM = "Respondé breve, en español y usando la conversación previa. No saludes de nuevo."


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # TEST B: memoria de nombre sin RAG.
    history = [
        {"role": "user", "content": "Me llamo Mateo."},
        {"role": "assistant", "content": "Encantada, Mateo. ¿En qué te ayudo?"},
    ]
    name_messages = build_chat_messages(
        SYSTEM,
        history,
        "¿Cómo te dije que me llamaba?",
    )
    name_answer = generate_answer(name_messages)
    print(f"name_memory={'PASS' if 'mateo' in name_answer.lower() else 'FAIL'}")
    print(f"name_answer={name_answer}")

    # TEST A: la query vectorial incorpora solo el último turno, con límite.
    water_history = [
        {"role": "user", "content": "Quiero visitar un lugar con agua."},
        {"role": "assistant", "content": "Podés considerar el Salto del Penitente y Villa Serrana."},
    ]
    retrieval_query = build_retrieval_query(water_history, "¿Y cuál de esos sirve mejor para ir con niños?")
    assert len(retrieval_query) <= 1200
    assert "lugar con agua" in retrieval_query
    assert "niños" in retrieval_query
    followup_messages = build_chat_messages(
        SYSTEM,
        water_history,
        "¿Y cuál de esos sirve mejor para ir con niños?",
    )
    followup_answer = generate_answer(followup_messages)
    print("followup_context=PASS")
    print(f"followup_answer={followup_answer}")

    # Truncado: seis turnos completos y exclusión del turno actual.
    canonical = []
    for turn in range(8):
        canonical.extend([
            {"turn_id": turn, "role": "user", "content": f"u{turn}"},
            {"turn_id": turn, "role": "assistant", "content": f"a{turn}"},
        ])
    canonical.append({"turn_id": 8, "role": "user", "content": "actual"})
    projected = history_for_llm(canonical, current_turn_id=8, max_turns=6)
    print(f"history_limit={'PASS' if len(projected) == 12 else 'FAIL'}")
    print(f"current_question_excluded={'PASS' if all(m['content'] != 'actual' for m in projected) else 'FAIL'}")


if __name__ == "__main__":
    main()
