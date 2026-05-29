"""
chunk_text.py
=============

Divide un texto largo en fragmentos pequeños ("chunks").

¿Por qué dividir?
Los modelos de embeddings y de lenguaje funcionan mejor con trozos de tamaño
manejable. Además, recuperar fragmentos pequeños y específicos da mejores
resultados que recuperar un documento entero.

Dos conceptos clave:
- chunk_size: tamaño máximo (en caracteres) de cada fragmento.
- overlap:    cuántos caracteres se repiten entre un fragmento y el siguiente.
              El solapamiento evita "cortar" una idea justo en el límite y
              perder contexto entre fragmentos.

No usamos los splitters de LangChain: hacemos una división simple y entendible.
"""

from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """
    Parte `text` en fragmentos de hasta `chunk_size` caracteres, con `overlap`
    caracteres de solapamiento entre fragmentos consecutivos.

    Ejemplo con chunk_size=10, overlap=3:
        "0123456789ABCDEF"
        -> "0123456789", "789ABCDEF" (los últimos 3 del anterior se repiten)

    Devuelve una lista de strings. Nunca incluye fragmentos vacíos.
    """
    texto = (text or "").strip()
    if not texto:
        return []

    # Validaciones simples para evitar bucles infinitos o configuraciones raras.
    if chunk_size <= 0:
        chunk_size = 900
    if overlap < 0 or overlap >= chunk_size:
        overlap = chunk_size // 4  # un cuarto del tamaño es un valor sensato

    chunks: list[str] = []
    inicio = 0
    longitud = len(texto)

    while inicio < longitud:
        fin = inicio + chunk_size
        fragmento = texto[inicio:fin].strip()

        if fragmento:
            chunks.append(fragmento)

        # Avanzamos restando el solapamiento para repetir un poco de contexto.
        inicio += chunk_size - overlap

    return chunks
