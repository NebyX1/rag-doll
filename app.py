"""app.py · GIANA · Asistente de voz híbrido (voice-first).

Arquitectura:
    LOCAL GPU : STT (Parakeet) · Embeddings (Qwen3) · TTS (Kokoro) · Qdrant
    CLOUD     : LLM (Qwen2.5-3B-Instruct) en Featherless AI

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
import hashlib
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
from giana.conversation import history_for_llm
from giana.config import settings
from giana.gpu_runtime import get_gpu_info, log_vram, require_cuda
from giana.stt_local import STTLocalError, transcribe_audio, warmup_stt
from giana.tts_local import TTSLocalError, generate_speech, warmup_tts
from giana.embeddings import warmup_embeddings
from giana.voice_pipeline import run_text_pipeline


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
            f"- LLM: Qwen2.5-3B-Instruct (Featherless AI)"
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
    defaults = {
        "voice_turn_id": 0,
        "next_turn_id": 0,
        "input_phase": "ready",
        "pending_audio": None,
        "pending_audio_hash": None,
        "pending_text": None,
        "pending_input_type": None,
        "pending_turn_id": None,
        "pending_response_mode": None,
        "last_processed_audio_hash": None,
        "processed_audio_keys": set(),
        "completed_turn_ids": set(),
        "processed_turn_ids": set(),
        "turn_statuses": {},
        "autoplay_message_id": None,
        "autoplay_consumed_ids": set(),
        "input_error": None,
        "scroll_after_turn": False,
    }
    for name, value in defaults.items():
        if name not in st.session_state:
            st.session_state[name] = value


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


def render_message(msg: dict, *, autoplay: bool = False) -> None:
    """Renderiza un mensaje persistido o el mensaje del turno en curso."""
    with st.chat_message(msg["role"]):
        if msg["role"] == "user" and msg.get("input_type") == "voice":
            st.markdown(f"📝 **Entendí:**\n\n{msg['content']}")
            return

        if msg["role"] == "assistant" and msg.get("response_mode") == "voice":
            audio = msg.get("audio") or msg.get("audio_b64")
            if audio:
                st.markdown("#### 🔊 Respuesta de GIANA")
                # st.audio es un widget nativo persistente: sobrevive reruns
                # sin destruirse, a diferencia de components.html() que recrea
                # el iframe en cada ejecución cortando la reproducción.
                audio_bytes = (
                    base64.b64decode(audio)
                    if isinstance(audio, str)
                    else audio
                )
                st.audio(audio_bytes, format="audio/wav", autoplay=autoplay)
                with st.expander("Ver transcripción"):
                    st.markdown(msg["content"])
            else:
                st.markdown(msg["content"])
        else:
            st.markdown(msg["content"])

        render_sources(msg.get("docs"))
        render_performance(msg.get("metrics"))


def render_history() -> None:
    """Renderiza únicamente mensajes, en orden cronológico."""
    for msg in st.session_state.messages:
        render_message(msg)


def render_thinking() -> str:
    return """
    <div class="giana-thinking" role="status">
        ✨ GIANA está preparando la respuesta...
        <span class="giana-thinking-dots"><span class="giana-thinking-dot"></span>
        <span class="giana-thinking-dot"></span><span class="giana-thinking-dot"></span></span>
    </div>"""


def render_voice_preparing() -> str:
    return """
    <div class="giana-voice-preparing" role="status">
        🎙️ GIANA está preparando su voz
        <span class="giana-mini-bars"><span></span><span></span><span></span><span></span><span></span></span>
    </div>"""


def build_audio_player_html(
    audio_data: bytes | str,
    content_type: str,
    player_id: str,
    *,
    autoplay: bool = False,
) -> str:
    audio_b64 = (
        audio_data
        if isinstance(audio_data, str)
        else base64.b64encode(audio_data).decode("ascii")
    )
    safe_id = html.escape(player_id, quote=True)
    ct = html.escape(content_type, quote=True)
    autoplay_attr = " autoplay" if autoplay else ""
    autoplay_script = (
        'a.play().catch(()=>set(false,"▶️ Presioná Play"));'
        if autoplay
        else ""
    )
    return f"""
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
          <audio id="audio-giana-{safe_id}" controls preload="metadata"{autoplay_attr}>
            <source src="data:{ct};base64,{audio_b64}" type="{ct}">
          </audio>
        </div>
        <script>
          const a=document.getElementById("audio-giana-{safe_id}");
          const s=document.getElementById("status-{safe_id}");
          const b=document.getElementById("bars-{safe_id}");
          const set=(sp,t)=>{{ b.classList.toggle("active",sp); s.textContent=t; }};
          a.addEventListener("play",()=>set(true,"🔊 GIANA está hablando"));
          a.addEventListener("playing",()=>set(true,"🔊 GIANA está hablando"));
          a.addEventListener("pause",()=>set(false,"⏸️ En pausa"));
          a.addEventListener("ended",()=>set(false,"🔊 Reproducción finalizada"));
          {autoplay_script}
        </script>"""


def _render_audio_html(
    audio_data: bytes | str,
    content_type: str,
    player_id: str,
    *,
    autoplay: bool = False,
) -> None:
    components.html(
        build_audio_player_html(
            audio_data,
            content_type,
            player_id,
            autoplay=autoplay,
        ),
        height=145,
    )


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
        c3.metric("LLM TTFT", f"{metrics.get('llm_ttft',0):.2f} s")
        c3.metric("LLM total", f"{metrics.get('llm_total',0):.2f} s")
        c4.metric("Kokoro", f"{metrics.get('tts_elapsed',0):.2f} s")
        c4.metric("TTS RTF", f"{metrics.get('tts_rtf',0):.3f}")
        st.metric("TOTAL", f"{metrics.get('total_elapsed',0):.2f} s")
        if metrics.get("vram_peak_mib"):
            st.caption(f"VRAM peak: {metrics['vram_peak_mib']:.0f} MiB")


# -------------------------------------------------------------------------
# Composer conversacional y ciclo de vida del turno
# -------------------------------------------------------------------------
def _message_exists(turn_id: int, role: str) -> bool:
    return any(
        msg.get("turn_id") == turn_id and msg.get("role") == role
        for msg in st.session_state.messages
    )


def _clear_pending_input() -> None:
    st.session_state.pending_audio = None
    st.session_state.pending_audio_hash = None
    st.session_state.pending_text = None
    st.session_state.pending_input_type = None
    st.session_state.pending_turn_id = None
    st.session_state.pending_response_mode = None


def _finish_turn(turn_id: int) -> None:
    st.session_state.completed_turn_ids.add(turn_id)
    st.session_state.processed_turn_ids.add(turn_id)
    st.session_state.turn_statuses[turn_id] = "complete"
    st.session_state.voice_turn_id += 1
    st.session_state.input_phase = "ready"
    st.session_state.scroll_after_turn = True
    _clear_pending_input()


def _consume_autoplay(message_id: str) -> bool:
    """Autoriza autoplay una vez sin provocar rerun ni efectos en playback."""
    if (
        st.session_state.autoplay_message_id != message_id
        or message_id in st.session_state.autoplay_consumed_ids
    ):
        return False
    st.session_state.autoplay_consumed_ids.add(message_id)
    st.session_state.autoplay_message_id = None
    return True


def _fail_audio_input(message: str) -> None:
    st.session_state.input_error = message
    st.session_state.voice_turn_id += 1
    st.session_state.input_phase = "ready"
    _clear_pending_input()
    st.rerun(scope="fragment")


def queue_voice_input(audio_b64: str, rms: float | None) -> None:
    """Encola una grabación y elimina el recorder usado mediante rerun."""
    if rms is not None and rms < 0.01:
        _fail_audio_input("No detecté voz en la grabación. Probá de nuevo.")

    try:
        audio_bytes = base64.b64decode(audio_b64, validate=True)
    except ValueError:
        _fail_audio_input("La grabación recibida no tiene un formato WAV válido.")
        return

    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
    audio_key = f"{st.session_state.voice_turn_id}:{audio_hash}"
    if audio_key in st.session_state.processed_audio_keys:
        return

    turn_id = st.session_state.next_turn_id
    st.session_state.next_turn_id += 1
    st.session_state.processed_audio_keys.add(audio_key)
    st.session_state.last_processed_audio_hash = audio_hash
    st.session_state.pending_audio = audio_bytes
    st.session_state.pending_audio_hash = audio_hash
    st.session_state.pending_input_type = "voice"
    st.session_state.pending_turn_id = turn_id
    st.session_state.pending_response_mode = st.session_state.response_mode
    st.session_state.turn_statuses[turn_id] = "pending"
    st.session_state.input_phase = "processing_user_audio"
    st.rerun(scope="fragment")


def queue_text_input(question: str) -> None:
    """Encola texto usando el mismo ciclo secuencial que la entrada de voz."""
    safe_question = (question or "").strip()
    if not safe_question or st.session_state.input_phase != "ready":
        return
    turn_id = st.session_state.next_turn_id
    st.session_state.next_turn_id += 1
    st.session_state.pending_text = safe_question
    st.session_state.pending_input_type = "text"
    st.session_state.pending_turn_id = turn_id
    st.session_state.pending_response_mode = st.session_state.response_mode
    st.session_state.turn_statuses[turn_id] = "pending"
    st.session_state.input_phase = "generating_answer"
    st.rerun(scope="fragment")


def process_pending_turn() -> None:
    """Procesa exactamente una vez el turno encolado, sin renderizar composer."""
    turn_id = st.session_state.pending_turn_id
    input_type = st.session_state.pending_input_type
    response_mode = st.session_state.pending_response_mode
    if turn_id is None or input_type not in {"voice", "text"}:
        st.session_state.input_phase = "ready"
        _clear_pending_input()
        st.rerun(scope="fragment")
    if turn_id in st.session_state.processed_turn_ids:
        st.session_state.input_phase = "ready"
        _clear_pending_input()
        return

    # Un rerun excepcional durante una inferencia no debe volver a llamar al
    # STT/LLM/TTS. El turno queda visible como error recuperable.
    if st.session_state.turn_statuses.get(turn_id) == "processing":
        if not _message_exists(turn_id, "assistant"):
            st.session_state.messages.append({
                "role": "assistant",
                "content": "El turno se interrumpió antes de completarse. Probá enviarlo nuevamente.",
                "id": f"turn-{turn_id}-assistant",
                "turn_id": turn_id,
                "input_type": input_type,
                "response_mode": "text",
                "docs": [],
                "metrics": {},
                "status": "error",
            })
        st.session_state.turn_statuses[turn_id] = "error"
        st.session_state.processed_turn_ids.add(turn_id)
        st.session_state.input_phase = "ready"
        st.session_state.voice_turn_id += 1
        _clear_pending_input()
        return

    st.session_state.turn_statuses[turn_id] = "processing"

    started = time.perf_counter()
    stt_result = None
    if input_type == "voice":
        status = st.empty()
        status.markdown("🎧 **Entendiendo tu pregunta...**")
        try:
            stt_result = transcribe_audio(st.session_state.pending_audio)
        except STTLocalError as exc:
            status.empty()
            _fail_audio_input(str(exc))
            return
        status.empty()
        question = stt_result.text
    else:
        question = st.session_state.pending_text

    user_message = {
        "role": "user",
        "content": question,
        "id": f"turn-{turn_id}-user",
        "turn_id": turn_id,
        "input_type": input_type,
        "docs": [],
        "status": "complete",
    }
    if not _message_exists(turn_id, "user"):
        st.session_state.messages.append(user_message)
    render_message(user_message)

    st.session_state.input_phase = "generating_answer"
    with st.chat_message("assistant"):
        progress = st.empty()
        progress.markdown("🔎 **Buscando información...**", unsafe_allow_html=False)
        llm_history = history_for_llm(
            st.session_state.messages,
            current_turn_id=turn_id,
        )
        answer, metrics = run_text_pipeline(
            question,
            conversation_history=llm_history,
            response_mode=response_mode,
        )
        progress.empty()

    if stt_result is not None:
        metrics.audio_duration = stt_result.audio_duration
        metrics.stt_elapsed = stt_result.elapsed
        metrics.stt_rtf = stt_result.rtf
        metrics.transcription = stt_result.text

    response_audio = None
    if response_mode == "voice":
        st.session_state.input_phase = "generating_tts"
        preparing = st.empty()
        preparing.markdown("🎙️ **Preparando voz...**")
        try:
            tts_result = generate_speech(answer)
            response_audio = tts_result.audio
            metrics.tts_elapsed = tts_result.elapsed
            metrics.tts_duration = tts_result.duration
            metrics.tts_rtf = tts_result.rtf
        except TTSLocalError as exc:
            metrics.error = str(exc)
        finally:
            preparing.empty()

    metrics.total_elapsed = time.perf_counter() - started
    assistant_message = {
        "role": "assistant",
        "content": answer,
        "id": f"turn-{turn_id}-assistant",
        "turn_id": turn_id,
        "input_type": input_type,
        "response_mode": response_mode,
        "docs": metrics.retrieved_docs,
        "metrics": metrics.__dict__.copy(),
        "audio": response_audio,
        "audio_content_type": "audio/wav" if response_audio else None,
        "audio_duration": metrics.tts_duration if response_audio else 0.0,
        "status": "complete",
    }
    if not _message_exists(turn_id, "assistant"):
        st.session_state.messages.append(assistant_message)
    autoplay = bool(response_audio)
    if autoplay:
        st.session_state.autoplay_message_id = assistant_message["id"]
        autoplay = _consume_autoplay(assistant_message["id"])
    render_message(assistant_message, autoplay=autoplay)

    _finish_turn(turn_id)
    # Un único rerun global al completar el turno: actualiza el historial
    # fuera del fragment y muestra el nuevo composer. El audio ya se
    # reprodujo dentro del fragment; en el rerun global se renderiza desde
    # el historial con autoplay=False (autoplay_consumed_ids lo impide).
    st.rerun()


def render_autoscroll() -> None:
    """Baja una vez al nuevo composer, nunca durante streaming/procesamiento."""
    if not st.session_state.scroll_after_turn:
        return
    st.session_state.scroll_after_turn = False
    components.html(
        """
        <script>
          setTimeout(() => {
            const main = window.parent.document.querySelector('[data-testid="stMain"]');
            if (main) main.scrollTo({ top: main.scrollHeight, behavior: 'smooth' });
          }, 250);
        </script>
        """,
        height=0,
    )


def render_active_input() -> None:
    """Renderiza el único composer activo, siempre después del historial."""
    if st.session_state.input_phase != "ready":
        return
    if st.session_state.input_error:
        st.warning(st.session_state.input_error)
        st.session_state.input_error = None

    st.markdown("#### 🎙️ Preguntale a GIANA")
    recording = microphone_recorder(
        max_seconds=settings.stt_max_seconds,
        key=f"voice_recorder_{st.session_state.voice_turn_id}",
    )
    if recording and recording.get("audio_base64"):
        queue_voice_input(recording["audio_base64"], recording.get("rms"))

    st.caption("o escribí tu pregunta")
    question = st.chat_input(
        "O escribí tu pregunta...",
        key=f"text_composer_{st.session_state.voice_turn_id}",
    )
    if question:
        queue_text_input(question)


@st.fragment
def conversation_composer() -> None:
    """Fragment aislado: procesa el turno sin congelar el resto de la app.

    Mientras STT/RAG/LLM/TTS se ejecutan aquí, el historial, sidebar,
    reproductores anteriores y hero permanecen visibles y estables.
    Los reruns internos usan scope='fragment' para no re-ejecutar toda la app.
    Al completar el turno, un único rerun global actualiza el historial.
    """
    if st.session_state.input_phase == "ready":
        render_active_input()
    else:
        process_pending_turn()
        if st.session_state.input_phase == "ready":
            render_active_input()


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
    render_autoscroll()
    conversation_composer()


if __name__ == "__main__":
    main()
