"""voice_pipeline.py · Orquestador completo del pipeline de voz híbrido.

Flujo:
    GRABAR (WAV bytes)
        -> Parakeet STT (GPU local)
        -> Qwen3 Embedding (GPU local)
        -> Qdrant (local)
        -> Qwen2.5-3B-Instruct LLM (Featherless cloud, streaming)
        -> Kokoro TTS (GPU local)
        -> Audio WAV (bytes)

Mide tiempos de cada fase y devuelve métricas para el panel de rendimiento.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import torch

from giana.ai_client_config import AIClientError, generate_answer_stream
from giana.config import settings
from giana.conversation import build_chat_messages, build_retrieval_query
from giana.embeddings import embed_query
from giana.formatting import build_user_prompt
from giana.guardrails import answer_fixed_question, normalize_question
from giana.gpu_runtime import log_vram
from giana.prompts import FALLBACK_ANSWER, SYSTEM_PROMPT
from giana.qdrant_store import search_similar
from giana.stt_local import STTLocalError, STTResult, transcribe_audio
from giana.tts_local import LocalTTSResult, TTSLocalError, generate_speech

logger = logging.getLogger(__name__)


@dataclass
class PipelineMetrics:
    audio_duration: float = 0.0
    stt_elapsed: float = 0.0
    stt_rtf: float = 0.0
    embedding_elapsed: float = 0.0
    qdrant_elapsed: float = 0.0
    llm_ttft: float = 0.0
    llm_total: float = 0.0
    tts_elapsed: float = 0.0
    tts_duration: float = 0.0
    tts_rtf: float = 0.0
    total_elapsed: float = 0.0
    transcription: str = ""
    answer: str = ""
    retrieved_docs: list = field(default_factory=list)
    vram_peak_mib: float = 0.0
    error: str | None = None


def _retrieve(question: str) -> tuple[list[dict], str, float, float]:
    """Recupera contexto: embedding + Qdrant. Devuelve (docs, ctx, emb_t, qdrant_t).

    El qdrant_t mide SOLO query_points + procesamiento de resultados.
    El tiempo de embedding se mide por separado.
    """
    started = time.perf_counter()
    vector = embed_query(question)
    emb_elapsed = time.perf_counter() - started

    # Qdrant: SOLO query_points, sin collection_exists ni health checks.
    started = time.perf_counter()
    documents = search_similar(vector, top_k=settings.TOP_K, collection_name=settings.qdrant_collection)
    relevantes = [d for d in documents if d.get("score", 0.0) >= settings.SCORE_THRESHOLD]
    qdrant_elapsed = time.perf_counter() - started

    logger.info(
        "[RETRIEVAL] embedding=%.3fs qdrant_query=%.3fs hits=%d relevantes=%d",
        emb_elapsed,
        qdrant_elapsed,
        len(documents),
        len(relevantes),
    )

    if not relevantes:
        return [], "", emb_elapsed, qdrant_elapsed

    from giana.formatting import format_context

    context = format_context(relevantes)
    return relevantes, context, emb_elapsed, qdrant_elapsed


def run_voice_pipeline(
    audio_bytes: bytes,
    conversation_history: list[dict[str, str]] | None = None,
) -> tuple[LocalTTSResult | None, PipelineMetrics]:
    """Ejecuta el pipeline completo: STT -> RAG -> LLM -> TTS.

    Devuelve (audio_result, metrics). audio_result puede ser None si hay
    errores o el modo texto. metrics siempre tiene los tiempos parciales.
    """
    metrics = PipelineMetrics()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    total_start = time.perf_counter()

    # 1) STT local.
    try:
        stt_result = transcribe_audio(audio_bytes)
        metrics.audio_duration = stt_result.audio_duration
        metrics.stt_elapsed = stt_result.elapsed
        metrics.stt_rtf = stt_result.rtf
        metrics.transcription = stt_result.text
    except STTLocalError as exc:
        metrics.error = str(exc)
        metrics.total_elapsed = time.perf_counter() - total_start
        return None, metrics

    question = stt_result.text
    if not question:
        metrics.error = "La transcripción está vacía."
        metrics.total_elapsed = time.perf_counter() - total_start
        return None, metrics

    # 2) Respuestas fijas (guardrails).
    normalizada = normalize_question(question)
    fija = answer_fixed_question(normalizada)
    if fija is not None:
        answer = fija
        metrics.answer = answer
    else:
        # 3) RAG: embedding + Qdrant.
        history = conversation_history or []
        retrieval_query = build_retrieval_query(history, question)
        docs, context, emb_t, q_t = _retrieve(retrieval_query)
        metrics.retrieved_docs = docs
        metrics.embedding_elapsed = emb_t
        metrics.qdrant_elapsed = q_t

        user_prompt = build_user_prompt(question, context, response_mode="voice")
        messages = build_chat_messages(SYSTEM_PROMPT, history, user_prompt)

        # 4) LLM streaming (Gemma 4 E2B-it vía Featherless).
        llm_start = time.perf_counter()
        answer = ""
        ttft = None
        try:
            for chunk in generate_answer_stream(
                messages, rag_context_chars=len(context)
            ):
                if ttft is None:
                    ttft = time.perf_counter() - llm_start
                answer += chunk
        except AIClientError as exc:
            metrics.error = str(exc)
            answer = "Lo siento, ahora mismo no puedo generar una respuesta. Intentalo de nuevo."
        metrics.llm_ttft = ttft or 0.0
        metrics.llm_total = time.perf_counter() - llm_start
        if not answer:
            answer = FALLBACK_ANSWER
        metrics.answer = answer

    # 5) TTS local (Kokoro GPU).
    try:
        tts_result = generate_speech(answer)
        metrics.tts_elapsed = tts_result.elapsed
        metrics.tts_duration = tts_result.duration
        metrics.tts_rtf = tts_result.rtf
    except TTSLocalError as exc:
        metrics.error = str(exc)
        metrics.total_elapsed = time.perf_counter() - total_start
        return None, metrics

    metrics.total_elapsed = time.perf_counter() - total_start
    if torch.cuda.is_available():
        metrics.vram_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    log_vram("after pipeline")
    return tts_result, metrics


def run_text_pipeline(
    question: str,
    conversation_history: list[dict[str, str]] | None = None,
    response_mode: str = "text",
) -> tuple[str, PipelineMetrics]:
    """Pipeline texto: pregunta -> RAG -> LLM streaming. Devuelve (answer, metrics)."""
    metrics = PipelineMetrics()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    total_start = time.perf_counter()

    if not question or not question.strip():
        metrics.error = "Pregunta vacía."
        metrics.total_elapsed = time.perf_counter() - total_start
        return "", metrics

    normalizada = normalize_question(question)
    fija = answer_fixed_question(normalizada)
    if fija is not None:
        metrics.answer = fija
        metrics.total_elapsed = time.perf_counter() - total_start
        return fija, metrics

    history = conversation_history or []
    retrieval_query = build_retrieval_query(history, question)
    docs, context, emb_t, q_t = _retrieve(retrieval_query)
    metrics.retrieved_docs = docs
    metrics.embedding_elapsed = emb_t
    metrics.qdrant_elapsed = q_t

    user_prompt = build_user_prompt(question, context, response_mode=response_mode)
    messages = build_chat_messages(SYSTEM_PROMPT, history, user_prompt)
    llm_start = time.perf_counter()
    answer = ""
    ttft = None
    try:
        for chunk in generate_answer_stream(messages, rag_context_chars=len(context)):
            if ttft is None:
                ttft = time.perf_counter() - llm_start
            answer += chunk
    except AIClientError as exc:
        metrics.error = str(exc)
        answer = "Lo siento, ahora mismo no puedo generar una respuesta."
    metrics.llm_ttft = ttft or 0.0
    metrics.llm_total = time.perf_counter() - llm_start
    if not answer:
        answer = FALLBACK_ANSWER
    metrics.answer = answer
    metrics.total_elapsed = time.perf_counter() - total_start
    if torch.cuda.is_available():
        metrics.vram_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return answer, metrics
