"""
config.py
=========

Centraliza TODA la configuración del proyecto en un único lugar.

¿Por qué un solo archivo de configuración?
- Para no repetir `os.getenv(...)` por todos lados.
- Para tener valores por defecto claros.
- Para validar al arrancar que existan las variables críticas.

Las variables se leen desde un archivo `.env` ubicado en la raíz del proyecto.
NUNCA imprimimos las claves secretas (API keys) por seguridad.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# -------------------------------------------------------------------------
# 1) Localizamos la raíz del proyecto y cargamos el archivo .env
# -------------------------------------------------------------------------
# `__file__` es este archivo: <raiz>/giana/config.py
# .parent      -> carpeta giana/
# .parent.parent -> raíz del proyecto (donde vive el .env)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Cargamos el .env si existe. Si no existe, dotenv simplemente no hace nada
# y usaremos los valores por defecto / variables del sistema.
load_dotenv(dotenv_path=ENV_PATH)


def _get(*names: str, default: str | None = None) -> str | None:
    """
    Devuelve el primer valor de entorno encontrado entre varios nombres posibles.

    Esto nos da tolerancia a distintos nombres de variable. Por ejemplo,
    algunos `.env` usan `QDRANT_COLLECTION` y otros `QDRANT_COLLECTION_NAME`.
    """
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip() != "":
            return value.strip()
    return default


class Settings:
    """
    Contenedor simple con toda la configuración.

    Usamos atributos de instancia (no clases complejas) para que sea fácil
    de leer incluso para principiantes.
    """

    def __init__(self) -> None:
        # ---- Ollama Cloud -------------------------------------------------
        self.OLLAMA_API_KEY: str | None = _get("OLLAMA_API_KEY")
        self.OLLAMA_BASE_URL: str = _get(
            "OLLAMA_BASE_URL", default="https://ollama.com/api"
        )
        self.OLLAMA_MODEL: str = _get("OLLAMA_MODEL", default="gemma3:cloud")
        # Ventana de contexto del modelo (en tokens). 8192 ≈ 8 mil tokens:
        # permite a GIANA "leer" más fragmentos recuperados a la vez.
        self.OLLAMA_NUM_CTX: int = int(
            _get("OLLAMA_NUM_CTX", "NUM_CTX", default="8192")
        )
        # Razonamiento interno ("thinking") de modelos como deepseek. Lo
        # desactivamos por defecto para responder MUCHO más rápido. Si querés
        # respuestas más "pensadas" (y lentas), poné OLLAMA_THINK=true en el .env.
        self.OLLAMA_THINK: bool = (
            _get("OLLAMA_THINK", default="false").lower() in ("1", "true", "yes", "si", "sí")
        )

        # ---- Qdrant -------------------------------------------------------
        self.QDRANT_URL: str = _get("QDRANT_URL", default="http://localhost:6333")
        self.QDRANT_API_KEY: str | None = _get("QDRANT_API_KEY")
        # Aceptamos ambos nombres por compatibilidad con .env existentes.
        self.QDRANT_COLLECTION_NAME: str = _get(
            "QDRANT_COLLECTION_NAME",
            "QDRANT_COLLECTION",
            default="giana_documents",
        )

        # ---- Embeddings ---------------------------------------------------
        self.EMBEDDING_MODEL_NAME: str = _get(
            "EMBEDDING_MODEL_NAME",
            "EMBEDDING_MODEL",
            default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        # El modelo paraphrase-multilingual-MiniLM-L12-v2 produce 384 dimensiones.
        self.VECTOR_SIZE: int = int(
            _get("EMBEDDING_VECTOR_SIZE", "VECTOR_SIZE", default="384")
        )

        # ---- Parámetros de recuperación -----------------------------------
        # TOP_K = cuántos fragmentos recuperamos de Qdrant por pregunta.
        # Subimos a 8 para aprovechar la ventana de contexto ampliada (8k).
        self.TOP_K: int = int(_get("TOP_K", default="8"))
        # SCORE_THRESHOLD = similitud mínima (0 a 1) para considerar un
        # fragmento relevante. Filtra resultados débiles para que GIANA no
        # use contexto poco relacionado. Cosine: 1.0 = idéntico, 0 = sin relación.
        self.SCORE_THRESHOLD: float = float(_get("SCORE_THRESHOLD", default="0.30"))
        # Tope de caracteres del contexto que enviamos al modelo. ~4 caracteres
        # por token => ~6000 tokens de contexto, dejando margen para el prompt
        # del sistema y la respuesta dentro de la ventana de 8k.
        self.MAX_CONTEXT_CHARS: int = int(
            _get("MAX_CONTEXT_CHARS", default="24000")
        )

        # ---- Generación ---------------------------------------------------
        # Temperatura baja => respuestas más consistentes y deterministas.
        self.LLM_TEMPERATURE: float = float(_get("LLM_TEMPERATURE", default="0.2"))

    def validate(self) -> list[str]:
        """
        Comprueba que existan las variables críticas.

        Devuelve una lista de mensajes de advertencia (vacía si todo está bien).
        No lanzamos excepción aquí para que Streamlit pueda mostrar el aviso
        de forma amigable en lugar de romperse.
        """
        warnings: list[str] = []

        if not self.OLLAMA_API_KEY:
            warnings.append(
                "Falta OLLAMA_API_KEY en el .env. GIANA no podrá generar respuestas."
            )
        if not self.QDRANT_URL:
            warnings.append("Falta QDRANT_URL en el .env. No se puede conectar a Qdrant.")
        if not self.OLLAMA_MODEL:
            warnings.append("Falta OLLAMA_MODEL en el .env.")

        return warnings


# -------------------------------------------------------------------------
# 2) Instancia única (singleton) que importa el resto del proyecto.
# -------------------------------------------------------------------------
# Importar `settings` desde otros módulos garantiza que todos comparten
# la misma configuración cargada una sola vez.
settings = Settings()


def get_settings() -> Settings:
    """Acceso por función, útil si se prefiere no importar la variable global."""
    return settings
