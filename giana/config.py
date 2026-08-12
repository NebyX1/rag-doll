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
        # ---- Proveedor de IA: Featherless ---------------------------------
        # El proveedor y los modelos viven en el entorno para que puedan
        # cambiarse sin modificar el pipeline RAG.
        self.featherless_api_key: str | None = _get("FEATHERLESS_API_KEY")
        self.featherless_base_url: str | None = _get("FEATHERLESS_BASE_URL")
        self.featherless_model_base: str | None = _get("FEATHERLESS_MODEL_BASE")
        self.featherless_model_tools: str | None = _get("FEATHERLESS_MODEL_TOOLS")
        self.featherless_model_fallback: str | None = _get("FEATHERLESS_MODEL_FALLBACK")
        self.ai_temperature: float = float(_get("AI_TEMPERATURE", default="0.2"))
        self.ai_max_tokens: int = int(_get("AI_MAX_TOKENS", default="2048"))
        self.ai_top_p: float = float(_get("AI_TOP_P", default="0.9"))
        self.giana_app_name: str = _get("GIANA_APP_NAME", default="GIANA") or "GIANA"
        self.giana_app_url: str | None = _get("GIANA_APP_URL")

        # ---- Backend de IA (selector de arquitectura) ---------------------
        self.ai_backend_default: str = (_get("AI_BACKEND_DEFAULT", default="hybrid") or "hybrid").lower()

        # ---- Featherless STT (Speech-to-Text) ------------------------------
        self.featherless_model_stt: str | None = _get("FEATHERLESS_MODEL_STT")
        self.featherless_stt_language: str = _get("FEATHERLESS_STT_LANGUAGE", default="es") or "es"
        self.featherless_stt_max_seconds: int = int(_get("FEATHERLESS_STT_MAX_SECONDS", default="10"))
        self.featherless_stt_timeout_seconds: int = int(_get("FEATHERLESS_STT_TIMEOUT_SECONDS", default="60"))

        # ---- Featherless Embeddings ---------------------------------------
        self.featherless_model_embedding: str | None = _get("FEATHERLESS_MODEL_EMBEDDING")
        self.featherless_embedding_dimensions: int = int(_get("FEATHERLESS_EMBEDDING_DIMENSIONS", default="384"))
        self.featherless_embedding_timeout_seconds: int = int(_get("FEATHERLESS_EMBEDDING_TIMEOUT_SECONDS", default="30"))

        # ---- Text to Speech ------------------------------------------------
        self.tts_enabled: bool = _get("TTS_ENABLED", default="true").lower() in (
            "1",
            "true",
            "yes",
            "si",
            "sí",
        )
        self.featherless_model_tts: str | None = _get("FEATHERLESS_MODEL_TTS")
        self.featherless_tts_voice: str = _get("FEATHERLESS_TTS_VOICE", default="af_heart") or "af_heart"
        self.featherless_model_tts_fallback: str | None = _get("FEATHERLESS_MODEL_TTS_FALLBACK")
        self.tts_language: str = _get("TTS_LANGUAGE", default="Spanish") or "Spanish"
        self.tts_default_response_mode: str = (
            _get("TTS_DEFAULT_RESPONSE_MODE", default="text") or "text"
        ).lower()
        self.tts_output_format: str = _get("TTS_OUTPUT_FORMAT", default="mp3") or "mp3"
        self.tts_timeout_seconds: int = int(_get("TTS_TIMEOUT_SECONDS", default="120"))
        self.tts_reference_audio_path: Path = PROJECT_ROOT / (
            _get("TTS_REFERENCE_AUDIO_PATH", default="data/voices/giana_reference.wav")
            or "data/voices/giana_reference.wav"
        )
        self.tts_reference_text_path: Path = PROJECT_ROOT / (
            _get("TTS_REFERENCE_TEXT_PATH", default="data/voices/giana_reference.txt")
            or "data/voices/giana_reference.txt"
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
        # Colección separada para embeddings de Featherless (NO mezclar con FastEmbed).
        self.QDRANT_COLLECTION_FEATHERLESS: str = _get(
            "QDRANT_COLLECTION_FEATHERLESS",
            default="giana_documents_featherless",
        ) or "giana_documents_featherless"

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

    def validate(self) -> list[str]:
        """
        Comprueba que existan las variables críticas.

        Devuelve una lista de mensajes de advertencia (vacía si todo está bien).
        No lanzamos excepción aquí para que Streamlit pueda mostrar el aviso
        de forma amigable en lugar de romperse.
        """
        warnings: list[str] = []

        if not self.featherless_api_key:
            warnings.append(
                "Falta FEATHERLESS_API_KEY en el .env. GIANA no podrá generar respuestas."
            )
        if not self.featherless_base_url:
            warnings.append("Falta FEATHERLESS_BASE_URL en el .env.")
        if not self.featherless_model_base:
            warnings.append("Falta FEATHERLESS_MODEL_BASE en el .env.")
        if not self.QDRANT_URL:
            warnings.append("Falta QDRANT_URL en el .env. No se puede conectar a Qdrant.")
        if self.ai_max_tokens < 1:
            warnings.append("AI_MAX_TOKENS debe ser mayor que cero.")
        if not 0 < self.ai_top_p <= 1:
            warnings.append("AI_TOP_P debe estar entre 0 (excluido) y 1.")
        if self.ai_backend_default not in {"hybrid", "featherless"}:
            warnings.append("AI_BACKEND_DEFAULT debe ser 'hybrid' o 'featherless'.")
        if self.tts_enabled and not self.featherless_model_tts:
            warnings.append("Falta FEATHERLESS_MODEL_TTS en el .env.")
        if self.tts_default_response_mode not in {"text", "voice"}:
            warnings.append("TTS_DEFAULT_RESPONSE_MODE debe ser 'text' o 'voice'.")
        if self.tts_timeout_seconds < 1:
            warnings.append("TTS_TIMEOUT_SECONDS debe ser mayor que cero.")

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
