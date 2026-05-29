"""
load_documents.py
=================

Lee los documentos de la carpeta `data/documents/`.

Soportamos archivos de texto plano (.txt), Markdown (.md) y PDF (.pdf).
La extracción del texto vive en `ingestion/extract.py`, así este módulo solo
se ocupa de recorrer la carpeta.

Cada documento se devuelve como un diccionario:
    {
        "text": "contenido completo del archivo",
        "source": "nombre_del_archivo.md",
        "metadata": {"path": "ruta/relativa"}
    }
"""

from __future__ import annotations

from pathlib import Path

from ingestion.extract import SUPPORTED_EXTENSIONS, extract_text_from_path

# Carpeta donde el usuario coloca sus documentos.
# Usamos pathlib para que funcione igual en Windows y Linux.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


def load_documents(documents_dir: Path | None = None) -> list[dict]:
    """
    Carga todos los documentos soportados de la carpeta indicada.

    Recorre la carpeta de forma recursiva (incluye subcarpetas). Ignora archivos
    vacíos y formatos no soportados.

    Devuelve una lista de diccionarios con `text`, `source` y `metadata`.
    """
    carpeta = documents_dir or DOCUMENTS_DIR

    if not carpeta.exists():
        # Si la carpeta no existe, la creamos vacía y avisamos con lista vacía.
        carpeta.mkdir(parents=True, exist_ok=True)
        return []

    documentos: list[dict] = []

    for ruta in sorted(carpeta.rglob("*")):
        if not ruta.is_file():
            continue
        if ruta.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            texto = extract_text_from_path(ruta).strip()
        except (UnicodeDecodeError, OSError, ValueError):
            # Si un archivo no se puede leer, lo saltamos sin romper la ingesta.
            continue

        if not texto:
            continue

        documentos.append(
            {
                "text": texto,
                "source": ruta.name,
                "metadata": {"path": str(ruta.relative_to(PROJECT_ROOT))},
            }
        )

    return documentos
