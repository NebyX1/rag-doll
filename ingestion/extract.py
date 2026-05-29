"""
extract.py
==========

Extrae texto plano desde distintos formatos de archivo.

Soporta:
- .txt  (texto plano)
- .md   (Markdown, se trata como texto plano)
- .pdf  (se extrae el texto de cada página con pypdf)

Está pensado para usarse en dos escenarios:
1. Leyendo archivos del disco (carpeta data/documents).
2. Leyendo archivos subidos desde la interfaz visual (bytes en memoria).

Por eso ofrece funciones que trabajan tanto con rutas como con bytes.
"""

from __future__ import annotations

import io
from pathlib import Path

# Extensiones que sabemos leer.
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def is_supported(filename: str) -> bool:
    """Indica si el archivo tiene una extensión soportada."""
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def _extract_pdf(data: bytes) -> str:
    """
    Extrae el texto de un PDF a partir de sus bytes.

    Usamos pypdf, que es ligero y suficiente para PDFs con texto. (Los PDFs
    escaneados como imágenes necesitarían OCR, que queda fuera de esta versión.)
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # mensaje claro si falta la dependencia
        raise ImportError(
            "Para leer PDFs necesitas instalar pypdf: pip install pypdf"
        ) from exc

    reader = PdfReader(io.BytesIO(data))
    partes: list[str] = []
    for page in reader.pages:
        texto = page.extract_text() or ""
        if texto.strip():
            partes.append(texto.strip())
    return "\n\n".join(partes)


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """
    Devuelve el texto contenido en `data`, según la extensión de `filename`.

    - PDF: se procesa con pypdf.
    - TXT / MD: se decodifica como UTF-8 (ignorando bytes problemáticos).

    Lanza ValueError si el formato no está soportado.
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(data).strip()

    if suffix in {".txt", ".md"}:
        return data.decode("utf-8", errors="ignore").strip()

    raise ValueError(f"Formato no soportado: {suffix}")


def extract_text_from_path(path: Path) -> str:
    """
    Lee un archivo del disco y devuelve su texto.

    Reutiliza `extract_text_from_bytes` para no duplicar lógica.
    """
    data = path.read_bytes()
    return extract_text_from_bytes(path.name, data)
