"""config.py · Configuración centralizada de GIANA.

Lee el .env una sola vez y expone un singleton `settings`. Ningún otro módulo
debe leer `os.getenv` directamente: todos importan desde aquí.

Arquitectura híbrida:
- LOCAL GPU : STT (Parakeet), Embeddings (Qwen3), TTS (Kokoro), Qdrant.
- CLOUD     : LLM (Qwen2.5-3B-Instruct) en Featherless AI.

NUNCA se imprimen las claves secretas.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del proyecto (donde vive el .env).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_PATH)


def _get(*names: str, default: str | None = None) -> str | None:
    """Devuelve el primer valor de entorno encontrado entre varios nombres."""
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip() != "":
            return value.strip()
    return default


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw and raw.strip() else default
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    try:
        return float(raw) if raw and raw.strip() else default
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    """Parsea booleanos de entorno sin caer en bool('false') == True."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on", "si", "sí"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


class Settings:
    """Contenedor simple con toda la configuración del proyecto."""

    def __init__(self) -> None:
        self.project_root: Path = PROJECT_ROOT

        # ---- CUDA / LOCAL AI ---------------------------------------------
        self.local_ai_device: str = _get("LOCAL_AI_DEVICE", default="cuda") or "cuda"
        self.local_ai_require_cuda: bool = _get_bool("LOCAL_AI_REQUIRE_CUDA", default=True)
        self.local_ai_gpu_index: int = _get_int("LOCAL_AI_GPU_INDEX", 0)
        self.gpu_residency_mode: str = (
            _get("GPU_RESIDENCY_MODE", default="all") or "all"
        ).lower()

        # ---- STT local ---------------------------------------------------
        self.stt_model: str = _get("STT_MODEL", default="nvidia/parakeet-tdt-0.6b-v3") or "nvidia/parakeet-tdt-0.6b-v3"
        self.stt_language: str = _get("STT_LANGUAGE", default="es") or "es"
        self.stt_max_seconds: int = _get_int("STT_MAX_SECONDS", 10)
        self.stt_sample_rate: int = _get_int("STT_SAMPLE_RATE", 16000)
        self.stt_dtype: str = _get("STT_DTYPE", default="float16") or "float16"

        # ---- Embeddings local --------------------------------------------
        self.embedding_model: str = _get("EMBEDDING_MODEL", default="Qwen/Qwen3-Embedding-0.6B") or "Qwen/Qwen3-Embedding-0.6B"
        self.embedding_dimensions: int = _get_int("EMBEDDING_DIMENSIONS", 1024)
        self.embedding_batch_size: int = _get_int("EMBEDDING_BATCH_SIZE", 16)
        self.embedding_max_length: int = _get_int("EMBEDDING_MAX_LENGTH", 2048)

        # ---- Qdrant ------------------------------------------------------
        self.qdrant_url: str = _get("QDRANT_URL", default="http://localhost:6333") or "http://localhost:6333"
        self.qdrant_api_key: str | None = _get("QDRANT_API_KEY")
        self.qdrant_collection: str = _get("QDRANT_COLLECTION", default="giana_qwen3_1024") or "giana_qwen3_1024"

        # Alias compatibles con código heredado de qdrant_store.
        self.QDRANT_URL: str = self.qdrant_url
        self.QDRANT_API_KEY: str | None = self.qdrant_api_key
        self.QDRANT_COLLECTION_NAME: str = self.qdrant_collection
        self.QDRANT_COLLECTION_FEATHERLESS: str = self.qdrant_collection
        self.VECTOR_SIZE: int = self.embedding_dimensions

        # ---- Featherless (solo LLM) --------------------------------------
        self.featherless_api_key: str | None = _get("FEATHERLESS_API_KEY")
        self.featherless_base_url: str | None = _get("FEATHERLESS_BASE_URL")
        self.featherless_model_base: str | None = _get("FEATHERLESS_MODEL_BASE")
        self.featherless_model_tools: str | None = _get("FEATHERLESS_MODEL_TOOLS")
        self.featherless_model_fallback: str | None = _get("FEATHERLESS_MODEL_FALLBACK")

        self.ai_temperature: float = _get_float("AI_TEMPERATURE", 0.7)
        self.ai_top_p: float = _get_float("AI_TOP_P", 0.95)
        self.ai_max_tokens: int = _get_int("AI_MAX_TOKENS", 1000)
        self.ai_enable_thinking: bool = _get_bool("AI_ENABLE_THINKING", False)
        self.conversation_max_turns: int = _get_int("CONVERSATION_MAX_TURNS", 6)
        self.retrieval_history_chars: int = _get_int("RETRIEVAL_HISTORY_CHARS", 1000)

        self.giana_app_name: str = _get("GIANA_APP_NAME", default="GIANA") or "GIANA"
        self.giana_app_url: str | None = _get("GIANA_APP_URL")

        # Compat con ai_client_config.
        self.ai_backend_default: str = "hybrid"

        # ---- TTS local (Kokoro) ------------------------------------------
        self.tts_model: str = _get("TTS_MODEL", default="hexgrad/Kokoro-82M") or "hexgrad/Kokoro-82M"
        self.tts_language: str = _get("TTS_LANGUAGE", default="e") or "e"
        self.tts_voice: str = _get("TTS_VOICE", default="ef_dora") or "ef_dora"
        self.tts_speed: float = _get_float("TTS_SPEED", 1.0)
        self.tts_device: str = _get("TTS_DEVICE", default="cuda") or "cuda"
        self.tts_enabled: bool = True
        self.tts_default_response_mode: str = (
            _get("TTS_DEFAULT_RESPONSE_MODE", default="voice") or "voice"
        ).lower()

        # ---- Recuperación (RAG) ------------------------------------------
        self.TOP_K: int = _get_int("TOP_K", 8)
        self.SCORE_THRESHOLD: float = _get_float("SCORE_THRESHOLD", 0.3)
        self.MAX_CONTEXT_CHARS: int = _get_int("MAX_CONTEXT_CHARS", 24000)

    def validate(self) -> list[str]:
        """Devuelve advertencias amigables (lista vacía si todo OK)."""
        warnings: list[str] = []

        if not self.featherless_api_key:
            warnings.append("Falta FEATHERLESS_API_KEY en el .env. GIANA no podrá generar respuestas (LLM).")
        if not self.featherless_base_url:
            warnings.append("Falta FEATHERLESS_BASE_URL en el .env.")
        if not self.featherless_model_base:
            warnings.append("Falta FEATHERLESS_MODEL_BASE en el .env.")
        if not self.qdrant_url:
            warnings.append("Falta QDRANT_URL en el .env. No se puede conectar a Qdrant.")
        if self.ai_max_tokens < 1:
            warnings.append("AI_MAX_TOKENS debe ser mayor que cero.")
        if not 0 < self.ai_top_p <= 1:
            warnings.append("AI_TOP_P debe estar entre 0 (excluido) y 1.")
        if self.gpu_residency_mode not in {"all", "sequential"}:
            warnings.append("GPU_RESIDENCY_MODE debe ser 'all' o 'sequential'.")
        if self.tts_default_response_mode not in {"text", "voice"}:
            warnings.append("TTS_DEFAULT_RESPONSE_MODE debe ser 'text' o 'voice'.")

        return warnings


# Singleton importado por el resto del proyecto.
settings = Settings()


def get_settings() -> Settings:
    """Acceso por función, útil si se prefiere no importar la variable global."""
    return settings
