"""
guardrails.py
=============

Reglas deterministas que se aplican ANTES de entrar al RAG.

¿Para qué? Algunas preguntas tienen una respuesta fija y conocida (por ejemplo
"¿quién eres?"). No tiene sentido gastar una llamada al modelo ni buscar en
Qdrant: respondemos directo.

Este módulo NO llama a Qdrant ni al proveedor de IA. Solo compara texto.
"""

from __future__ import annotations

import re
import unicodedata

from giana.prompts import FIXED_ANSWER_GIANA


def normalize_question(question: str) -> str:
    """
    Normaliza la pregunta para poder compararla de forma fiable.

    Pasos:
    - Quita espacios sobrantes.
    - Pasa todo a minúsculas.
    - Elimina signos de interrogación y puntuación básica.
    - Quita acentos (tildes) para que "quién" y "quien" se traten igual.
    """
    texto = (question or "").strip().lower()

    # Quitamos acentos: "quién" -> "quien".
    texto = "".join(
        c
        for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )

    # Quitamos signos de puntuación comunes y colapsamos espacios.
    texto = re.sub(r"[¿?¡!.,;:]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def answer_fixed_question(normalized_question: str) -> str | None:
    """
    Devuelve una respuesta fija si la pregunta coincide con un patrón conocido.

    Si no coincide con ninguno, devuelve None (significa: "seguí con el RAG").
    Trabajamos sobre la pregunta YA normalizada (sin tildes ni signos).
    """
    pregunta = normalized_question

    # --- ¿Quién eres / quién sos? (identidad de GIANA) ---
    identidad_giana = {
        "quien eres",
        "quien sos",
        "quien es tu",
        "quien es giana",
        "quien sos vos",
        "quien eres tu",
        "que sos",
        "que eres",
        "quien sos giana",
    }
    if pregunta in identidad_giana:
        return FIXED_ANSWER_GIANA

    return None
