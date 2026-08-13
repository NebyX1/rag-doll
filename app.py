"""app.py · GIANA · Asistente de voz híbrido (voice-first).

Arquitectura:
    LOCAL GPU : STT (Parakeet) · Embeddings (Qwen3) · TTS (Kokoro) · Qdrant
    CLOUD     : LLM (Gemma 4 E2B-it) en Featherless AI

UI voice-first:
    1. Hero + grabador de micrófono (waveform real, auto-stop 10s).
    2. STT local muestra la transcripción.
    3. RAG local + LLM cloud generan la respuesta.
    4. TTS local reproduce audio en el navegador.
    5. Selector 💬 Texto / 🔊 Voz para la respuesta.
    6. st.chat_input como alternativa de entrada por texto.
    7. Panel de rendimiento con métricas de cada fase.
"""

from __future__ import annotations

import base64
import html
import logging
import sys
import time
import warnings

# Suprimir warnings ruidosos de transformers/torch que inundan la consola
# pero no afectan la funcionalidad (image processors de modelos que no usamos,
# weight_norm deprecation, dropout de RNN, etc.).
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings(
    "ignore",
    message="Torchaudio's I/O functions now support.*",
    category=UserWarning,
)
logging.getLogger("transformers").setLevel(logging.CRITICAL)
logging.getLogger("transformers.utils.auto_docstring").disabled = True

import streamlit as st
import streamlit.components.v1 as components

from components.microphone_recorder import microphone_recorder
from giana.config import settings
from giana.gpu_runtime import get_gpu_info, log_vram, require_cuda
from giana.stt_local import STTLocalError, transcribe_audio, warmup_stt
from giana.tts_local import LocalTTSResult, TTSLocalError, generate_speech, warmup_tts
from giana.embeddings import warmup_embeddings
from giana.voice_pipeline import run_text_pipeline, run_voice_pipeline


# -------------------------------------------------------------------------
# Configuración de página
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="GIANA · Asistente de Viajes | Geoparque Manantiales Serranos",
    page_icon="🏔️",
    layout="wide",
)


def _stdout_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --g-verde:#2f6b4f; --g-agua:#3a8fa6; }
        .stApp {
            background:
                radial-gradient(1200px 500px at 80% -10%, rgba(58,143,166,0.10), transparent),
                radial-gradient(900px 400px at -10% 10%, rgba(47,107,79,0.10), transparent);
        }
        .giana-hero {
            background: linear-gradient(135deg, var(--g-verde) 0%, var(--g-agua) 100%);
            color:#fff; border-radius:18px; padding:1.6rem 1.8rem; margin-bottom:1.2rem;
            box-shadow:0 10px 30px rgba(47,107,79,0.25);
        }
        .giana-hero h1 { margin:0 0 .3rem 0; font-size:1.8rem; font-weight:800; letter-spacing:.3px; }
        .giana-hero p { margin:0; opacity:.95; font-size:1.02rem; }
        .giana-chip {
            display:inline-block; background:rgba(255,255,255,0.18);
            border:1px solid rgba(255,255,255,0.35); color:#fff;
            padding:.18rem .65rem; border-radius:999px; font-size:.8rem; margin:.35rem .35rem 0 0;
        }
        .giana-thinking {
            display:inline-flex; align-items:center; gap:.28rem;
            color:#2f6b4f; background:rgba(47,107,79,.08);
            border:1px solid rgba(47,107,79,.16); border-radius:999px;
            padding:.48rem .78rem; font-size:.9rem;
        }
        .giana-thinking-dots { display:inline-flex; gap:.16rem; margin-left:.08rem; }
        .giana-thinking-dot {
            width:.32rem; height:.32rem; background:#3a8fa6; border-radius:50%;
            animation: giana-bounce 1.1s infinite ease-in-out;
        }
        .giana-thinking-dot:nth-child(2) { animation-delay:.14s; }
        .giana-thinking-dot:nth-child(3) { animation-delay:.28s; }
        @keyframes giana-bounce {
            0%,60%,100% { transform:translateY(0); opacity:.45; }
            30% { transform:translateY(-.23rem); opacity:1; }
        }
        .giana-voice-preparing {
            display:inline-flex; align-items:center; gap:.55rem;
            color:#22677b; background:rgba(58,143,166,.10);
            border:1px solid rgba(58,143,166,.20); border-radius:14px;
            padding:.58rem .82rem; font-size:.9rem;
        }
        .giana-mini-bars { display:inline-flex; gap:.13rem; align-items:center; height:1rem; }
        .giana-mini-bars span {
            width:.18rem; height:.42rem; border-radius:1rem; background:#3a8fa6;
            animation: giana-bars .8s ease-in-out infinite alternate;
        }
        .giana-mini-bars span:nth-child(2) { height:.82rem; animation-delay:.16s; }
        .giana-mini-bars span:nth-child(3) { height:.57rem; animation-delay:.31s; }
        .giana-mini-bars span:nth-child(4) { height:.95rem; animation-delay:.09s; }
        .giana-mini-bars span:nth-child(5) { height:.68rem; animation-delay:.24s; }
        @keyframes giana-bars { to { transform:scaleY(.35); opacity:.45; } }
        .gpu-badge {
            display:inline-block; background:rgba(76,175,80,.12);
            color:#2e7d32; border:1px solid rgba(76,175,80,.25);
            padding:.2rem .6rem; border-radius:8px; font-size:.8rem; font-weight:600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------------------
# Caché de modelos GPU (Streamlit cache_resource)
# -------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def preload_gpu_runtime() -> dict:
    """Pre-carga los tres modelos GPU y reporta VRAM. Solo una vez."""
    info = require_cuda()
    log_vram("before models")
    warmup_stt()
    warmup_embeddings()
    warmup_tts()
    vram = log_vram("after all models")
    return {
        "device": info.device_name,
        "vram_total_gib": info.vram_total_bytes / (1024 ** 3),
        "vram_allocated_mib": vram["allocated_mib"],
        "residency": settings.gpu_residency_mode,
    }


@st.cache_resource(show_spinner=False)
def preload_gpu_only_stt() -> bool:
    warmup_stt()
    return True


# -------------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------------
def render_sidebar(gpu_info: dict) -> None:
    with st.sidebar:
        st.header("🏔️ Sobre GIANA")
        st.write(
            "Soy tu asistente de viajes para el **Geoparque Manantiales "
            "Serranos**, en Lavalleja, Uruguay."
        )

        st.header("⚙️ Arquitectura")
        st.markdown(
            "**LOCAL GPU**\n"
            f"- STT: Parakeet TDT 0.6B\n"
            f"- Embeddings: Qwen3-Embedding 0.6B\n"
            f"- TTS: Kokoro-82M\n"
            f"- Qdrant: `{settings.qdrant_collection}`\n\n"
            "**CLOUD**\n"
            f"- LLM: Gemma 4 E2B-it (Featherless AI)"
        )

        st.divider()
        st.markdown(
            f"<span class='gpu-badge'>GPU: {gpu_info['device']} · "
            f"{gpu_info['vram_total_gib']:.1f} GiB · "
            f"{gpu_info['vram_allocated_mib']:.0f} MiB usados</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"Residencia de modelos: **{gpu_info['residency']}**")

        warnings = settings.validate()
        if warnings:
            st.warning("Revisá tu .env:\n\n- " + "\n- ".join(warnings))


# -------------------------------------------------------------------------
# Historial
# -------------------------------------------------------------------------
def init_history() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def init_response_mode() -> None:
    if "response_mode" not in st.session_state:
        m = settings.tts_default_response_mode
        st.session_state.response_mode = m if m in {"text", "voice"} else "voice"


def render_sources(docs: list | None) -> None:
    if not docs:
        return
    with st.expander("📄 Fuentes utilizadas"):
        for i, doc in enumerate(docs, start=1):
            st.markdown(f"**Doc {i}** · `{doc.get('source','desconocido')}` · score `{doc.get('score',0):.3f}`")
            st.caption(doc.get("text", "")[:400] + "…")


def render_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("audio_b64"):
                _render_audio_html(msg["audio_b64"], msg.get("audio_ct", "audio/wav"), f"hist-{msg['id']}")
            render_sources(msg.get("docs"))


def render_thinking() -> str:
    return """
    <div class="giana-thinking" role="status">
        GIANA está pensando
        <span class="giana-thinking-dots"><span class="giana-thinking-dot"></span>
        <span class="giana-thinking-dot"></span><span class="giana-thinking-dot"></span></span>
    </div>"""


def render_voice_preparing() -> str:
    return """
    <div class="giana-voice-preparing" role="status">
        🎙️ GIANA está preparando su voz
        <span class="giana-mini-bars"><span></span><span></span><span></span><span></span><span></span></span>
    </div>"""


def _render_audio_html(audio_data: bytes | str, content_type: str, player_id: str) -> None:
    audio_b64 = (
        audio_data
        if isinstance(audio_data, str)
        else base64.b64encode(audio_data).decode("ascii")
    )
    safe_id = html.escape(player_id, quote=True)
    ct = html.escape(content_type, quote=True)
    components.html(
        f"""
        <style>
          body {{ margin:0; font-family:sans-serif; color:#2f6b4f; }}
          .voice-card {{ border:1px solid rgba(47,107,79,.18); border-radius:14px;
            padding:.7rem; background:rgba(47,107,79,.04); }}
          .voice-status {{ display:flex; align-items:center; gap:.45rem; font-size:.88rem; margin-bottom:.45rem; }}
          .bars {{ display:inline-flex; height:1rem; align-items:center; gap:2px; }}
          .bars i {{ display:block; width:3px; height:4px; border-radius:4px; background:#3a8fa6; }}
          .bars.active i {{ animation: talk .68s ease-in-out infinite alternate; }}
          .bars.active i:nth-child(2) {{ height:13px; animation-delay:.16s; }}
          .bars.active i:nth-child(3) {{ height:8px; animation-delay:.32s; }}
          .bars.active i:nth-child(4) {{ height:15px; animation-delay:.08s; }}
          .bars.active i:nth-child(5) {{ height:10px; animation-delay:.24s; }}
          .bars.active i:nth-child(6) {{ height:14px; animation-delay:.4s; }}
          @keyframes talk {{ to {{ transform:scaleY(.35); opacity:.4; }} }}
          audio {{ width:100%; }}
        </style>
        <div class="voice-card">
          <div class="voice-status"><span id="status-{safe_id}">🔊 Listo</span>
            <span id="bars-{safe_id}" class="bars"><i></i><i></i><i></i><i></i><i></i><i></i></span></div>
          <audio id="audio-{safe_id}" controls preload="metadata" autoplay>
            <source src="data:{ct};base64,{audio_b64}" type="{ct}">
          </audio>
        </div>
        <script>
          const a=document.getElementById("audio-{safe_id}");
          const s=document.getElementById("status-{safe_id}");
          const b=document.getElementById("bars-{safe_id}");
          const set=(sp,t)=>{{ b.classList.toggle("active",sp); s.textContent=t; }};
          a.addEventListener("play",()=>set(true,"🔊 GIANA está hablando"));
          a.addEventListener("playing",()=>set(true,"🔊 GIANA está hablando"));
          a.addEventListener("pause",()=>set(false,"⏸️ En pausa"));
          a.addEventListener("ended",()=>set(false,"🔊 Reproducción finalizada"));
          a.play().catch(()=>set(false,"▶️ Presioná Play"));
        </script>""",
        height=145,
    )


def render_audio_player(audio_bytes: bytes, player_id: str) -> None:
    _render_audio_html(audio_bytes, "audio/wav", player_id)


def render_response_mode() -> None:
    st.caption("Modo de respuesta")
    options = ["text", "voice"]
    labels = {"text": "💬 Texto", "voice": "🔊 Voz"}
    if hasattr(st, "segmented_control"):
        st.segmented_control("Modo", options, format_func=labels.get, key="response_mode", label_visibility="collapsed")
    else:
        st.radio("Modo", options, format_func=labels.get, horizontal=True, key="response_mode", label_visibility="collapsed")


def render_performance(metrics: dict | None) -> None:
    if not metrics:
        return
    with st.expander("⚡ Rendimiento", expanded=False):
        gpu = get_gpu_info()
        st.caption(f"GPU: {gpu.device_name} · {gpu.vram_total_bytes/(1024**3):.1f} GB")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("STT Parakeet", f"{metrics.get('stt_elapsed',0):.2f} s")
        c1.metric("STT RTF", f"{metrics.get('stt_rtf',0):.3f}")
        c2.metric("Qwen embedding", f"{metrics.get('embedding_elapsed',0):.2f} s")
        c2.metric("Qdrant", f"{metrics.get('qdrant_elapsed',0):.2f} s")
        c3.metric("Gemma TTFT", f"{metrics.get('llm_ttft',0):.2f} s")
        c3.metric("Gemma total", f"{metrics.get('llm_total',0):.2f} s")
        c4.metric("Kokoro", f"{metrics.get('tts_elapsed',0):.2f} s")
        c4.metric("TTS RTF", f"{metrics.get('tts_rtf',0):.3f}")
        st.metric("TOTAL", f"{metrics.get('total_elapsed',0):.2f} s")
        if metrics.get("vram_peak_mib"):
            st.caption(f"VRAM peak: {metrics['vram_peak_mib']:.0f} MiB")


# -------------------------------------------------------------------------
# Procesamiento de audio del grabador
# -------------------------------------------------------------------------
def process_audio_input(audio_b64: str | None, rms: float | None) -> None:
    """Procesa audio grabado: STT -> RAG -> LLM -> (TTS si modo voz)."""
    if not audio_b64:
        return
    if rms is not None and rms < 0.01:
        st.warning("No detecté voz en la grabación. Probá de nuevo.")
        return

    import base64 as b64mod

    # Streamlit vuelve a ejecutar el script cuando un componente emite valor.
    # Evita que el mismo WAV vuelva a transcribirse/generarse en cada rerun.
    audio_fingerprint = hash(audio_b64)
    if st.session_state.get("last_processed_audio") == audio_fingerprint:
        return
    st.session_state.last_processed_audio = audio_fingerprint

    try:
        audio_bytes = b64mod.b64decode(audio_b64, validate=True)
    except ValueError:
        st.error("La grabación recibida no tiene un formato WAV válido. Probá nuevamente.")
        return

    response_mode = st.session_state.response_mode
    msg_id = str(int(time.time() * 1000))

    with st.chat_message("user"):
        # Primero mostramos un placeholder mientras transcribe.
        ph = st.empty()
        ph.markdown("📝 _Transcribiendo..._")
        try:
            stt_result = transcribe_audio(audio_bytes)
        except STTLocalError as exc:
            ph.empty()
            st.error(str(exc))
            return
        ph.empty()
        pregunta = stt_result.text
        st.markdown(f"📝 _Entendí:_ **{pregunta}**")

    st.session_state.messages.append({"role": "user", "content": f"📝 {pregunta}", "id": msg_id, "docs": []})

    # Respuesta de GIANA.
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown(render_thinking(), unsafe_allow_html=True)

        if response_mode == "text":
            answer, metrics = run_text_pipeline(pregunta)
            thinking.empty()
            st.markdown(answer)
            render_sources(metrics.retrieved_docs)
            render_performance(metrics.__dict__)
            st.session_state.messages.append({
                "role": "assistant", "content": answer, "id": msg_id,
                "docs": metrics.retrieved_docs, "audio_b64": None,
            })
        else:
            tts_result, metrics = run_voice_pipeline(audio_bytes)
            thinking.empty()
            if tts_result is None:
                # TTS falló, mostramos texto.
                st.warning("No pude generar la voz. La respuesta en texto:")
                st.markdown(metrics.answer)
                render_sources(metrics.retrieved_docs)
                render_performance(metrics.__dict__)
            else:
                st.markdown("#### 🔊 Respuesta de GIANA")
                render_audio_player(tts_result.audio, f"resp-{msg_id}")
                with st.expander("Ver transcripción"):
                    st.markdown(metrics.answer)
                render_sources(metrics.retrieved_docs)
                render_performance(metrics.__dict__)
                audio_b64 = base64.b64encode(tts_result.audio).decode("ascii")
                st.session_state.messages.append({
                    "role": "assistant", "content": metrics.answer, "id": msg_id,
                    "docs": metrics.retrieved_docs, "audio_b64": audio_b64,
                    "audio_ct": "audio/wav",
                })


def process_text_input(pregunta: str) -> None:
    """Procesa entrada de texto: RAG -> LLM -> (TTS si modo voz)."""
    msg_id = str(int(time.time() * 1000))
    response_mode = st.session_state.response_mode

    with st.chat_message("user"):
        st.markdown(pregunta)
    st.session_state.messages.append({"role": "user", "content": pregunta, "id": msg_id, "docs": []})

    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown(render_thinking(), unsafe_allow_html=True)

        if response_mode == "text":
            answer, metrics = run_text_pipeline(pregunta)
            thinking.empty()
            st.markdown(answer)
            render_sources(metrics.retrieved_docs)
            render_performance(metrics.__dict__)
            st.session_state.messages.append({
                "role": "assistant", "content": answer, "id": msg_id,
                "docs": metrics.retrieved_docs, "audio_b64": None,
            })
        else:
            from giana.voice_pipeline import _retrieve
            from giana.formatting import build_user_prompt
            from giana.guardrails import answer_fixed_question, normalize_question
            from giana.ai_client_config import AIClientError, generate_answer_stream
            from giana.prompts import FALLBACK_ANSWER, SYSTEM_PROMPT
            from giana.voice_pipeline import PipelineMetrics

            metrics = PipelineMetrics()
            import time as _t
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            total_start = _t.perf_counter()

            normalizada = normalize_question(pregunta)
            fija = answer_fixed_question(normalizada)
            if fija is not None:
                answer = fija
            else:
                docs, context, emb_t, q_t = _retrieve(pregunta)
                metrics.retrieved_docs = docs
                metrics.embedding_elapsed = emb_t
                metrics.qdrant_elapsed = q_t
                user_prompt = build_user_prompt(pregunta, context)
                llm_start = _t.perf_counter()
                answer = ""
                ttft = None
                try:
                    for chunk in generate_answer_stream(SYSTEM_PROMPT, user_prompt):
                        if ttft is None:
                            ttft = _t.perf_counter() - llm_start
                        answer += chunk
                except AIClientError as exc:
                    metrics.error = str(exc)
                    answer = "Lo siento, ahora mismo no puedo generar una respuesta."
                metrics.llm_ttft = ttft or 0.0
                metrics.llm_total = _t.perf_counter() - llm_start
                if not answer:
                    answer = FALLBACK_ANSWER

            metrics.answer = answer
            thinking.empty()
            preparing = st.empty()
            preparing.markdown(render_voice_preparing(), unsafe_allow_html=True)
            try:
                tts_result = generate_speech(answer)
                metrics.tts_elapsed = tts_result.elapsed
                metrics.tts_duration = tts_result.duration
                metrics.tts_rtf = tts_result.rtf
            except TTSLocalError as exc:
                preparing.empty()
                st.warning("No pude generar la voz. La respuesta en texto:")
                st.markdown(answer)
                render_sources(metrics.retrieved_docs)
                metrics.total_elapsed = _t.perf_counter() - total_start
                render_performance(metrics.__dict__)
                st.session_state.messages.append({
                    "role": "assistant", "content": answer, "id": msg_id,
                    "docs": metrics.retrieved_docs, "audio_b64": None,
                })
                return
            preparing.empty()
            st.markdown("#### 🔊 Respuesta de GIANA")
            render_audio_player(tts_result.audio, f"resp-{msg_id}")
            with st.expander("Ver transcripción"):
                st.markdown(answer)
            render_sources(metrics.retrieved_docs)
            metrics.total_elapsed = _t.perf_counter() - total_start
            if torch.cuda.is_available():
                metrics.vram_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            render_performance(metrics.__dict__)
            audio_b64 = base64.b64encode(tts_result.audio).decode("ascii")
            st.session_state.messages.append({
                "role": "assistant", "content": answer, "id": msg_id,
                "docs": metrics.retrieved_docs, "audio_b64": audio_b64,
                "audio_ct": "audio/wav",
            })


# -------------------------------------------------------------------------
# App principal
# -------------------------------------------------------------------------
def main() -> None:
    _stdout_utf8()
    inject_styles()
    init_history()
    init_response_mode()

    # Pre-carga modelos GPU (una sola vez, cacheado).
    with st.spinner("Cargando modelos GPU (Parakeet, Qwen3, Kokoro)..."):
        gpu_info = preload_gpu_runtime()

    render_sidebar(gpu_info)

    st.markdown(
        """
        <div class="giana-hero">
            <h1>✈️ GIANA · Asistente de Viajes</h1>
            <p>Tu guía local del <strong>Geoparque Manantiales Serranos</strong>,
            en Lavalleja, Uruguay. Hablale o escribile y armamos juntos tu próxima escapada.</p>
            <div>
                <span class="giana-chip">⛰️ Sierras</span>
                <span class="giana-chip">💧 Manantiales</span>
                <span class="giana-chip">🥾 Senderos</span>
                <span class="giana-chip">🌿 Naturaleza</span>
                <span class="giana-chip">🍷 Gastronomía</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    # Selector de modo de respuesta.
    c1, c2 = st.columns([1, 2])
    with c1:
        render_response_mode()
    with c2:
        st.caption(f"Modelos GPU residentes: Parakeet + Qwen3 + Kokoro (~{gpu_info['vram_allocated_mib']:.0f} MiB)")

    if not st.session_state.messages:
        st.info(
            "¡Hola! Soy **GIANA** 🌄 Hablame o escribime sobre el Geoparque "
            "Manantiales Serranos: paseos, itinerarios, naturaleza o gastronomía."
        )

    render_history()

    # Grabador propio: waveform real, stop manual y corte local a 10 segundos.
    st.markdown("#### 🎙️ Preguntale a GIANA")
    recording = microphone_recorder(
        max_seconds=settings.stt_max_seconds,
        key="giana_microphone_recorder",
    )
    if recording and recording.get("audio_base64"):
        process_audio_input(recording["audio_base64"], recording.get("rms"))

    # Entrada de texto alternativa.
    pregunta = st.chat_input("O escribí tu pregunta...")
    if pregunta:
        process_text_input(pregunta)


if __name__ == "__main__":
    main()
