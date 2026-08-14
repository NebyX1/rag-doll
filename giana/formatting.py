"""
formatting.py
=============

Funciones pequeñas y reutilizables para dar formato a textos:
- el contexto recuperado desde Qdrant,
- el prompt final que enviamos al modelo.

Mantener el formateo aislado hace que el flujo principal (graph.py) sea más limpio.
"""

from __future__ import annotations

from giana.config import settings


def format_context(documents: list[dict]) -> str:
    """
    Convierte la lista de documentos recuperados en un texto legible.

    Usamos separadores claros para que el modelo distinga cada fragmento:

        [Documento 1 | fuente: archivo.md]
        contenido del fragmento...

        [Documento 2 | fuente: otro.md]
        ...

    Respetamos un tope de caracteres (settings.MAX_CONTEXT_CHARS) para no
    desbordar la ventana de contexto del modelo.

    Si no hay documentos, devolvemos una cadena vacía.
    """
    if not documents:
        return ""

    bloques: list[str] = []
    total = 0
    limite = settings.MAX_CONTEXT_CHARS
    for i, doc in enumerate(documents, start=1):
        fuente = doc.get("source", "desconocido")
        texto = doc.get("text", "").strip()
        bloque = f"[Documento {i} | fuente: {fuente}]\n{texto}"

        # Si agregar este bloque supera el tope, paramos para no exceder el contexto.
        if total + len(bloque) > limite and bloques:
            break
        bloques.append(bloque)
        total += len(bloque)

    return "\n\n".join(bloques)


def build_user_prompt(question: str, context: str, response_mode: str = "text") -> str:
    """
    Construye el mensaje de usuario que recibe el modelo.

    Buena práctica de contexto largo: poner los DOCUMENTOS arriba (entre
    etiquetas <contexto>) y la PREGUNTA al final. Esto mejora la calidad de la
    respuesta en ventanas de contexto grandes.

    Hay dos situaciones:
    - CON información verificada (contexto): se la entregamos como fuente
      principal y le pedimos que responda apoyándose en ella, de forma natural.
    - SIN información (saludos, charla casual o temas sin documentos): le pedimos
      que responda igual, como una guía local real, con honestidad y sin inventar.

    La identidad y el tono de GIANA viven en prompts.SYSTEM_PROMPT.
    """
    pregunta = (question or "").strip()

    voice_instruction = (
        "\n\nLa respuesta se escuchará por voz: respondé de forma conversacional "
        "y concisa, normalmente en 2 a 5 frases, salvo que haga falta ampliar."
        if response_mode == "voice"
        else ""
    )

    if context.strip():
        return (
            "<contexto>\n"
            f"{context}\n"
            "</contexto>\n\n"
            "Arriba tenés información verificada sobre el Geoparque Manantiales "
            "Serranos. Usala como tu fuente principal para los datos concretos.\n\n"
            f"Mensaje de la persona: {pregunta}\n\n"
            "Respondé de forma natural y conversacional, como una guía local, "
            "apoyándote en esa información. Si algún detalle puntual no aparece, "
            "decilo con naturalidad y ayudá con lo que sí sabés."
            f"{voice_instruction}"
        )

    return (
        f"Mensaje de la persona: {pregunta}\n\n"
        "No se encontró información específica en la base de conocimiento para "
        "este mensaje. Respondé igualmente como GIANA, de forma cálida y natural "
        "(como una guía local del Geoparque Manantiales Serranos). Si es un saludo "
        "o charla casual, conversá con naturalidad y ofrecé tu ayuda para planear "
        "el viaje. Si te piden un dato concreto que no tenés, admitilo con "
        "honestidad sin inventar y proponé cómo podés ayudar."
        f"{voice_instruction}"
    )
