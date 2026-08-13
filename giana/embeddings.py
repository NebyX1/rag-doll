"""embeddings.py · Embeddings locales con Qwen3-Embedding-0.6B en CUDA.

Sustituye a la versión anterior basada en FastEmbed (ONNX 384 dim). Ahora
usamos sentence-transformers sobre PyTorch CUDA, con el modelo
Qwen/Qwen3-Embedding-0.6B (1024 dim, FP16).

Decisiones:
- Modelo cargado una sola vez (cacheado con @lru_cache) y residente en GPU.
- FP16 en CUDA. No exigimos FlashAttention 2: se usa SDPA estándar.
- Qwen3-Embedding soporta instrucciones. Para queries usamos una instrucción
  corta en inglés que describe la tarea de retrieval. Los documentos se
  embeben sin instrucción (estrategia oficial de Qwen3-Embedding: los
  documentos no llevan instrucción, solo las queries).
- Embeddings normalizados (normalize_embeddings=True) para usar Cosine.
- Batching con EMBEDDING_BATCH_SIZE=16, con reintentos reduciendo el batch
  si CUDA OOM.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache

import torch

from giana.config import settings
from giana.gpu_runtime import device, log_vram, require_cuda

logger = logging.getLogger(__name__)


class EmbeddingLocalError(RuntimeError):
    """Error del embedding local."""


# Instrucción de retrieval para queries (Qwen3-Embedding).
# El formato oficial recomienda prefijar la query con una instrucción que
# describa la tarea. Documentos NO llevan instrucción.
RETRIEVAL_INSTRUCTION = (
    "Instruct: Retrieve relevant passages from the Lavalleja tourism knowledge "
    "base that answer the user's Spanish question.\nQuery: {question}"
)


@lru_cache(maxsize=1)
def _load_model():
    """Carga el modelo Qwen3-Embedding una sola vez en GPU."""
    require_cuda()
    from sentence_transformers import SentenceTransformer

    dev = device()
    model_name = settings.embedding_model
    logger.info("[EMB] Cargando %s en %s (fp16)...", model_name, dev)
    log_vram("before embeddings load")
    started = time.perf_counter()

    model = SentenceTransformer(
        model_name,
        device=str(dev),
        model_kwargs={"torch_dtype": torch.float16},
    )
    model.eval()
    elapsed = time.perf_counter() - started
    log_vram("after embeddings load")
    logger.info("[EMB] Cargado en %.2fs", elapsed)
    return model


def warmup_embeddings() -> None:
    """Calienta el modelo con una frase corta."""
    model = _load_model()
    _ = model.encode(
        ["hola"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    logger.info("[EMB] warmup OK")


def _encode_batch(
    texts: list[str],
    batch_size: int,
    is_query: bool = False,
) -> list[list[float]]:
    """Codifica una lista de textos en lotes. Devuelve vectores normalizados."""
    model = _load_model()
    prompts: list[str] = []
    if is_query:
        # Las queries se prefijan con la instrucción de retrieval.
        prompts = [RETRIEVAL_INSTRUCTION.format(question=t) for t in texts]
    else:
        # Los documentos se embeben sin instrucción.
        prompts = texts

    current_batch = batch_size
    while True:
        try:
            vectors = model.encode(
                prompts,
                batch_size=current_batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return [v.tolist() for v in vectors]
        except torch.cuda.OutOfMemoryError:
            if current_batch <= 1:
                log_vram("EMB OOM irrecoverable")
                raise
            new_batch = max(1, current_batch // 2)
            logger.warning(
                "[EMB] OOM con batch=%d, reintentando con batch=%d", current_batch, new_batch
            )
            from giana.gpu_runtime import clear_cuda_cache

            clear_cuda_cache()
            current_batch = new_batch


def embed_text(text: str) -> list[float]:
    """Genera el embedding de UN texto (tratado como query)."""
    safe_text = (text or "").strip()
    if not safe_text:
        return [0.0] * settings.embedding_dimensions
    vectors = _encode_batch([safe_text], batch_size=1, is_query=True)
    return vectors[0]


def embed_query(question: str) -> list[float]:
    """Genera el embedding de una pregunta (con instrucción de retrieval)."""
    return embed_text(question)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Genera embeddings para MUCHOS textos (documentos, sin instrucción)."""
    if not texts:
        return []
    safe_texts = [(t or "").strip() or " " for t in texts]
    return _encode_batch(safe_texts, batch_size=settings.embedding_batch_size, is_query=False)


def embed_queries(queries: list[str]) -> list[list[float]]:
    """Genera embeddings para varias queries (con instrucción)."""
    if not queries:
        return []
    safe = [(q or "").strip() or " " for q in queries]
    return _encode_batch(safe, batch_size=1, is_query=True)