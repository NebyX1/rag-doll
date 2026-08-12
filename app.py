"""
app.py
======

Interfaz de usuario de GIANA con Streamlit.

GIANA es una **asistente de viajes** del Geoparque Manantiales Serranos
(Lavalleja, Uruguay).

IMPORTANTE: este archivo solo se ocupa de la UI. Toda la lógica (embeddings,
Qdrant, prompts, LangGraph y el proveedor de IA) vive en el paquete `giana`. Aquí únicamente
llamamos a `stream_giana(...)` y mostramos el resultado.

Ejecuta la app con:
    streamlit run app.py
"""

import base64
import html

import streamlit as st
import streamlit.components.v1 as components

from giana.ai_client_config import validate_model_availability
from giana.config import settings
from giana.graph import stream_giana
from giana.stt_client import STTClientError, transcribe_audio
from giana.tts_client import TTSClientError, TTSResult, generate_speech, get_tts_status

# -------------------------------------------------------------------------
# Configuración de la página
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="GIANA · Asistente de Viajes | Geoparque Manantiales Serranos",
    page_icon="🏔️",
    layout="wide",
)


# -------------------------------------------------------------------------
# Estética: paleta natural (sierras, agua, tierra). Evitamos el look genérico.
# -------------------------------------------------------------------------
def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --giana-verde: #2f6b4f;
            --giana-agua: #3a8fa6;
        }
        .stApp {
            background:
                radial-gradient(1200px 500px at 80% -10%, rgba(58,143,166,0.10), transparent),
                radial-gradient(900px 400px at -10% 10%, rgba(47,107,79,0.10), transparent);
        }
        .giana-hero {
            background: linear-gradient(135deg, var(--giana-verde) 0%, var(--giana-agua) 100%);
            color: #fff;
            border-radius: 18px;
            padding: 1.6rem 1.8rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 10px 30px rgba(47,107,79,0.25);
        }
        .giana-hero h1 {
            margin: 0 0 .3rem 0;
            font-size: 1.8rem;
            font-weight: 800;
            letter-spacing: .3px;
        }
        .giana-hero p {
            margin: 0;
            opacity: .95;
            font-size: 1.02rem;
        }
        .giana-chip {
            display: inline-block;
            background: rgba(255,255,255,0.18);
            border: 1px solid rgba(255,255,255,0.35);
            color: #fff;
            padding: .18rem .65rem;
            border-radius: 999px;
            font-size: .8rem;
            margin: .35rem .35rem 0 0;
        }
        .giana-thinking {
            display: inline-flex;
            align-items: center;
            gap: .28rem;
            color: #2f6b4f;
            background: rgba(47,107,79,.08);
            border: 1px solid rgba(47,107,79,.16);
            border-radius: 999px;
            padding: .48rem .78rem;
            font-size: .9rem;
        }
        .giana-thinking-dots {
            display: inline-flex;
            gap: .16rem;
            margin-left: .08rem;
        }
        .giana-thinking-dot {
            width: .32rem;
            height: .32rem;
            background: #3a8fa6;
            border-radius: 50%;
            animation: giana-bounce 1.1s infinite ease-in-out;
        }
        .giana-thinking-dot:nth-child(2) { animation-delay: .14s; }
        .giana-thinking-dot:nth-child(3) { animation-delay: .28s; }
        @keyframes giana-bounce {
            0%, 60%, 100% { transform: translateY(0); opacity: .45; }
            30% { transform: translateY(-.23rem); opacity: 1; }
        }
        .giana-voice-preparing {
            display: inline-flex;
            align-items: center;
            gap: .55rem;
            color: #22677b;
            background: rgba(58,143,166,.10);
            border: 1px solid rgba(58,143,166,.20);
            border-radius: 14px;
            padding: .58rem .82rem;
            font-size: .9rem;
        }
        .giana-mini-bars { display: inline-flex; gap: .13rem; align-items: center; height: 1rem; }
        .giana-mini-bars span {
            width: .18rem; height: .42rem; border-radius: 1rem; background: #3a8fa6;
            animation: giana-bars .8s ease-in-out infinite alternate;
        }
        .giana-mini-bars span:nth-child(2) { height: .82rem; animation-delay: .16s; }
        .giana-mini-bars span:nth-child(3) { height: .57rem; animation-delay: .31s; }
        .giana-mini-bars span:nth-child(4) { height: .95rem; animation-delay: .09s; }
        .giana-mini-bars span:nth-child(5) { height: .68rem; animation-delay: .24s; }
        @keyframes giana-bars { to { transform: scaleY(.35); opacity: .45; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------------------
# Precarga del modelo de embeddings (acelera la primera respuesta)
# -------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _preload_embeddings():
    """
    Carga el modelo de embeddings una sola vez y lo deja en caché.

    Así la primera pregunta no paga el costo de inicializar el modelo (que
    puede tardar unos segundos), mejorando la velocidad percibida.
    """
    from giana.embeddings import embed_text

    embed_text("hola")  # calienta el modelo
    return True


# -------------------------------------------------------------------------
# Barra lateral
# -------------------------------------------------------------------------
def render_sidebar() -> None:
    """Dibuja la barra lateral con información sobre GIANA y el geoparque."""
    with st.sidebar:
        st.header("🏔️ Sobre GIANA")
        st.write(
            "Soy tu asistente de viajes para el **Geoparque Manantiales "
            "Serranos**, en el departamento de Lavalleja (Uruguay). Te ayudo a "
            "descubrir las sierras, los manantiales, los paseos y la cultura "
            "de la región."
        )

        st.header("🧭 Qué puedo hacer")
        st.write(
            "- Recomendarte **lugares y paseos** (Minas, Villa Serrana, "
            "Cerro Arequita, Salto del Penitente…).\n"
            "- Sugerir **itinerarios** según tus días y tus gustos.\n"
            "- Contarte de **naturaleza, geología y cultura** local.\n"
            "- Orientarte sobre **gastronomía y experiencias** de la zona."
        )

        st.header("⚙️ Cómo funciona")
        st.write(
            "- Busca información en **Qdrant** (búsqueda semántica).\n"
            "- Orquesta el flujo con **LangGraph**.\n"
            "- Conversa mediante **Featherless AI**.\n"
            "- Tiene modo **Texto** y modo **Voz** preparado."
        )

        # Advertencias de configuración (sin revelar claves).
        warnings = settings.validate()
        if warnings:
            st.warning("Revisá tu archivo .env:\n\n- " + "\n- ".join(warnings))

        if (
            settings.featherless_api_key
            and settings.featherless_base_url
            and settings.featherless_model_base
        ):
            model_status = validate_model_availability()
            if model_status.get("warning"):
                st.warning(f"Modelo de IA: {model_status['warning']}")

        with st.expander("Estado del modo Voz", expanded=False):
            tts_status = get_tts_status()
            if tts_status.get("reason"):
                st.caption(tts_status["reason"])
            if not tts_status["reference_audio_available"]:
                st.caption("La referencia de voz es opcional y no está configurada.")
            if not tts_status["reference_text_available"]:
                st.caption("La transcripción de referencia es opcional y no está configurada.")


# -------------------------------------------------------------------------
# Historial de conversación en memoria de sesión
# -------------------------------------------------------------------------
def init_history() -> None:
    """Inicializa el historial de mensajes si aún no existe."""
    if "messages" not in st.session_state:
        st.session_state.messages = []  # lista de dicts {role, content, docs}


def render_sources(docs: list | None) -> None:
    """Muestra las fuentes utilizadas de forma plegada."""
    if not docs:
        return
    with st.expander("📄 Fuentes utilizadas"):
        for i, doc in enumerate(docs, start=1):
            st.markdown(
                f"**Documento {i}** · fuente: `{doc.get('source', 'desconocido')}`"
            )
            st.caption(doc.get("text", "")[:500] + "…")


def render_history() -> None:
    """Muestra los mensajes previos de la conversación."""
    for mensaje in st.session_state.messages:
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])
            render_sources(mensaje.get("docs"))


def render_thinking() -> str:
    """Devuelve el indicador que se muestra hasta recibir el primer fragmento."""
    return """
        <div class="giana-thinking" role="status">
            GIANA está pensando
            <span class="giana-thinking-dots" aria-label="">
                <span class="giana-thinking-dot"></span>
                <span class="giana-thinking-dot"></span>
                <span class="giana-thinking-dot"></span>
            </span>
        </div>
    """


def render_voice_preparing() -> str:
    """Muestra el estado entre la respuesta textual y la síntesis de audio."""
    return """
        <div class="giana-voice-preparing" role="status">
            🎙️ GIANA está preparando su voz
            <span class="giana-mini-bars" aria-label="">
                <span></span><span></span><span></span><span></span><span></span>
            </span>
        </div>
    """


def render_microphone_recorder(max_seconds: int = 10) -> None:
    """Renderiza el grabador de micrófono con waveform real y auto-stop."""
    components.html(
        f"""
        <style>
          .recorder-card {{
            border: 1px solid rgba(58,143,166,.25); border-radius: 14px;
            padding: 1rem; background: rgba(58,143,166,.06); margin-bottom: 1rem;
          }}
          .rec-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: .5rem; }}
          .rec-timer {{ font-family: monospace; font-size: 1.1rem; color: #2f6b4f; }}
          .rec-canvas {{ width: 100%; height: 60px; background: rgba(47,107,79,.06); border-radius: 8px; }}
          .rec-progress {{ width: 100%; height: 4px; background: rgba(47,107,79,.15); border-radius: 4px; margin: .5rem 0; }}
          .rec-progress-fill {{ height: 100%; background: #3a8fa6; border-radius: 4px; transition: width .1s; }}
          .rec-btn {{ background: #2f6b4f; color: white; border: none; border-radius: 10px; padding: .5rem 1.5rem; font-size: 1rem; cursor: pointer; font-weight: 600; }}
          .rec-btn:hover {{ background: #245540; }}
          .rec-btn.recording {{ background: #c0392b; }}
          .rec-status {{ font-size: .85rem; color: #6B7A90; margin-top: .5rem; }}
        </style>
        <div class="recorder-card">
          <div class="rec-header"><span><strong>🎙️ Grabar</strong></span><span class="rec-timer" id="rec-timer">00:00 / 00:{max_seconds:02d}</span></div>
          <canvas class="rec-canvas" id="rec-canvas"></canvas>
          <div class="rec-progress"><div class="rec-progress-fill" id="rec-fill" style="width:0%"></div></div>
          <div style="text-align:center"><button class="rec-btn" id="rec-btn" onclick="toggleRecording()">● Grabar</button></div>
          <div class="rec-status" id="rec-status"></div>
        </div>
        <script>
        let mediaRecorder=null, audioContext=null, analyser=null, animationId=null, chunks=[], startTime=0, timerId=null;
        const maxSec={max_seconds};
        const canvas=document.getElementById("rec-canvas"), ctx=canvas.getContext("2d");
        const btn=document.getElementById("rec-btn"), timerEl=document.getElementById("rec-timer");
        const fillEl=document.getElementById("rec-fill"), statusEl=document.getElementById("rec-status");
        function draw(){{if(!analyser)return;const b=analyser.frequencyBinCount;const d=new Uint8Array(b);analyser.getByteTimeDomainData(d);ctx.fillStyle="rgba(47,107,79,.06)";ctx.fillRect(0,0,canvas.width,canvas.height);ctx.lineWidth=2;ctx.strokeStyle="#3a8fa6";ctx.beginPath();const s=canvas.width/b;let x=0;for(let i=0;i<b;i++){{const v=d[i]/128;const y=v*canvas.height/2;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);x+=s;}}ctx.lineTo(canvas.width,canvas.height/2);ctx.stroke();animationId=requestAnimationFrame(draw);}}
        function stop(){{if(mediaRecorder&&mediaRecorder.state!=="inactive")mediaRecorder.stop();if(timerId)clearInterval(timerId);if(animationId)cancelAnimationFrame(animationId);btn.textContent="● Grabar";btn.classList.remove("recording");}}
        async function toggleRecording(){{if(mediaRecorder&&mediaRecorder.state==="recording"){{stop();return;}}try{{const stream=await navigator.mediaDevices.getUserMedia({{audio:true}});audioContext=new(window.AudioContext||window.webkitAudioContext)();analyser=audioContext.createAnalyser();analyser.fftSize=2048;const src=audioContext.createMediaStreamSource(stream);src.connect(analyser);canvas.width=canvas.offsetWidth;canvas.height=canvas.offsetHeight;draw();chunks=[];mediaRecorder=new MediaRecorder(stream);mediaRecorder.ondataavailable=e=>{{if(e.data.size>0)chunks.push(e.data);}};mediaRecorder.onstop=async()=>{{stream.getTracks().forEach(t=>t.stop());const blob=new Blob(chunks,{{type:"audio/webm"}});const ab=await blob.arrayBuffer();const ac2=new(window.AudioContext||window.webkitAudioContext)();const decoded=await ac2.decodeAudioData(ab);const wav=encWAV(decoded);const b64=ab2b64(wav);const rms=calcRMS(decoded);window.parent.postMessage({{type:"giana-audio-ready",base64:b64,rms:rms}},"*");if(rms<0.01)statusEl.textContent="No detecté voz en la grabación.";else statusEl.textContent="Audio listo. Transcribiendo...";}};mediaRecorder.start();startTime=Date.now();btn.textContent="⏹ Detener";btn.classList.add("recording");timerId=setInterval(()=>{{const e=(Date.now()-startTime)/1000;fillEl.style.width=Math.min(e/maxSec*100,100)+"%";timerEl.textContent="00:"+String(Math.floor(e)).padStart(2,"0")+" / 00:"+String(maxSec).padStart(2,"0");if(e>=maxSec)stop();}},100);}}catch(err){{statusEl.textContent="No pude acceder al micrófono: "+err.message;}}}}
        function encWAV(ab){{const sr=16000;const d=ab.getChannelData(0);const len=Math.ceil(d.length*sr/ab.sampleRate);const r=new Float32Array(len);for(let i=0;i<len;i++){{const idx=i*ab.sampleRate/sr;r[i]=d[Math.floor(idx)]||0;}}const buf=new ArrayBuffer(44+len*2);const v=new DataView(buf);const ws=(o,s)=>{{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));}};ws(0,"RIFF");v.setUint32(4,36+len*2,true);ws(8,"WAVE");ws(12,"fmt ");v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,sr,true);v.setUint32(28,sr*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);ws(36,"data");v.setUint32(40,len*2,true);let o=44;for(let i=0;i<len;i++){{const s=Math.max(-1,Math.min(1,r[i]));v.setInt16(o,s<0?s*0x8000:s*0x7FFF,true);o+=2;}}return buf;}}
        function calcRMS(ab){{const d=ab.getChannelData(0);let s=0;for(let i=0;i<d.length;i++)s+=d[i]*d[i];return Math.sqrt(s/d.length);}}
        function ab2b64(buf){{let b="";const bytes=new Uint8Array(buf);const c=0x8000;for(let i=0;i<bytes.length;i+=c)b+=String.fromCharCode.apply(null,bytes.subarray(i,i+c));return btoa(b);}}
        </script>
        """,
        height=220,
    )


def render_audio_player(result: TTSResult, player_id: str) -> None:
    """Renderiza un reproductor HTML5 cuyo ecualizador sigue eventos reales de audio."""
    audio_data = base64.b64encode(result.audio).decode("ascii")
    content_type = html.escape(result.content_type, quote=True)
    safe_id = html.escape(player_id, quote=True)
    components.html(
        f"""
        <style>
          body {{ margin: 0; font-family: sans-serif; color: #2f6b4f; }}
          .voice-card {{ border: 1px solid rgba(47,107,79,.18); border-radius: 14px; padding: .7rem; background: rgba(47,107,79,.04); }}
          .voice-status {{ display: flex; align-items: center; gap: .45rem; font-size: .88rem; margin-bottom: .45rem; }}
          .bars {{ display: inline-flex; height: 1rem; align-items: center; gap: 2px; }}
          .bars i {{ display: block; width: 3px; height: 4px; border-radius: 4px; background: #3a8fa6; }}
          .bars.active i {{ animation: talk .68s ease-in-out infinite alternate; }}
          .bars.active i:nth-child(2) {{ height: 13px; animation-delay: .16s; }}
          .bars.active i:nth-child(3) {{ height: 8px; animation-delay: .32s; }}
          .bars.active i:nth-child(4) {{ height: 15px; animation-delay: .08s; }}
          .bars.active i:nth-child(5) {{ height: 10px; animation-delay: .24s; }}
          .bars.active i:nth-child(6) {{ height: 14px; animation-delay: .4s; }}
          @keyframes talk {{ to {{ transform: scaleY(.35); opacity: .4; }} }}
          audio {{ width: 100%; }}
        </style>
        <div class="voice-card">
          <div class="voice-status"><span id="status-{safe_id}">🔊 Listo para reproducir</span><span id="bars-{safe_id}" class="bars"><i></i><i></i><i></i><i></i><i></i><i></i></span></div>
          <audio id="audio-{safe_id}" controls preload="metadata" autoplay>
            <source src="data:{content_type};base64,{audio_data}" type="{content_type}">
            Tu navegador no puede reproducir este audio.
          </audio>
        </div>
        <script>
          const audio = document.getElementById("audio-{safe_id}");
          const status = document.getElementById("status-{safe_id}");
          const bars = document.getElementById("bars-{safe_id}");
          const setSpeaking = (speaking, text) => {{ bars.classList.toggle("active", speaking); status.textContent = text; }};
          audio.addEventListener("play", () => setSpeaking(true, "🔊 GIANA está hablando"));
          audio.addEventListener("playing", () => setSpeaking(true, "🔊 GIANA está hablando"));
          audio.addEventListener("pause", () => setSpeaking(false, "⏸️ GIANA está en pausa"));
          audio.addEventListener("ended", () => setSpeaking(false, "🔊 Reproducción finalizada"));
          audio.play().catch(() => setSpeaking(false, "▶️ Presioná Play para escuchar a GIANA"));
        </script>
        """,
        height=145,
    )


def voice_error_message(error: TTSClientError) -> str:
    """Traduce errores conocidos de voz sin perder la respuesta de Nemotron."""
    if error.code == "invalid_voice":
        return "La voz configurada no está disponible. Revisá FEATHERLESS_TTS_VOICE."
    if error.code == "capacity_exhausted" or error.status_code == 503:
        return "El servicio de voz está temporalmente ocupado. Podés reintentar en unos segundos."
    if error.code == "insufficient_credits" or error.status_code == 402:
        return "El servicio de voz no tiene créditos disponibles en este momento."
    return "No pude generar la voz esta vez. La respuesta en texto sigue disponible."


def init_response_mode() -> None:
    """Inicializa el selector una vez por sesión."""
    if "response_mode" not in st.session_state:
        default_mode = settings.tts_default_response_mode
        st.session_state.response_mode = default_mode if default_mode in {"text", "voice"} else "text"


def init_ai_backend() -> None:
    """Inicializa el selector de motor de IA una vez por sesión."""
    if "ai_backend" not in st.session_state:
        default = settings.ai_backend_default
        st.session_state.ai_backend = default if default in {"hybrid", "featherless"} else "hybrid"


def init_input_mode() -> None:
    """Inicializa el selector de entrada una vez por sesión."""
    if "input_mode" not in st.session_state:
        st.session_state.input_mode = "text"


def render_ai_backend() -> None:
    """Muestra el selector persistente de motor de IA."""
    options = ["hybrid", "featherless"]
    labels = {"hybrid": "⚙️ Híbrido", "featherless": "☁️ Featherless Total"}
    if hasattr(st, "segmented_control"):
        st.segmented_control(
            "Motor de IA",
            options,
            format_func=labels.get,
            key="ai_backend",
            label_visibility="collapsed",
        )
    else:
        st.radio("Motor de IA", options, format_func=labels.get, horizontal=True, key="ai_backend", label_visibility="collapsed")


def render_input_mode() -> None:
    """Muestra el selector de entrada (Escribir / Hablar)."""
    options = ["text", "voice"]
    labels = {"text": "⌨️ Escribir", "voice": "🎙️ Hablar"}
    if hasattr(st, "segmented_control"):
        st.segmented_control(
            "Entrada",
            options,
            format_func=labels.get,
            key="input_mode",
            label_visibility="collapsed",
        )
    else:
        st.radio("Entrada", options, format_func=labels.get, horizontal=True, key="input_mode", label_visibility="collapsed")


def render_response_mode() -> None:
    """Muestra el selector persistente de presentación de la respuesta."""
    st.caption("Modo de respuesta")
    options = ["text", "voice"]
    labels = {"text": "💬 Texto", "voice": "🔊 Voz"}

    if hasattr(st, "segmented_control"):
        st.segmented_control(
            "Modo de respuesta",
            options,
            format_func=labels.get,
            key="response_mode",
            label_visibility="collapsed",
        )
    else:
        st.radio(
            "Modo de respuesta",
            options,
            format_func=labels.get,
            horizontal=True,
            key="response_mode",
            label_visibility="collapsed",
        )



# -------------------------------------------------------------------------
# Aplicación principal
# -------------------------------------------------------------------------
def main() -> None:
    inject_styles()
    render_sidebar()
    init_history()
    init_response_mode()
    init_ai_backend()
    init_input_mode()
    _preload_embeddings()

    st.markdown(
        """
        <div class="giana-hero">
            <h1>✈️ GIANA · Asistente de Viajes</h1>
            <p>Tu guía local del <strong>Geoparque Manantiales Serranos</strong>,
            en Lavalleja, Uruguay. Contame qué te gusta y armamos juntos tu próxima escapada.</p>
            <div>
                <span class="giana-chip">⛰️ Sierras</span>
                <span class="giana-chip">💧 Manantiales</span>
                <span class="giana-chip">🥾 Senderos</span>
                <span class="giana-chip">🌿 Naturaleza</span>
                <span class="giana-chip">🍷 Gastronomía</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Selectores independientes: Motor de IA, Entrada, Respuesta.
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("Motor de IA")
        render_ai_backend()
    with c2:
        st.caption("Entrada")
        render_input_mode()
    with c3:
        st.caption("Respuesta")
        render_response_mode()

    # Mensaje de bienvenida solo si no hay conversación todavía.
    if not st.session_state.messages:
        st.info(
            "¡Hola! Soy **GIANA** 🌄 ¿Estás pensando una escapada por el "
            "Geoparque Manantiales Serranos? Preguntame por paseos, itinerarios, "
            "naturaleza o gastronomía de la región."
        )

    render_history()

    # Entrada: si el usuario seleccionó "Hablar", mostramos el grabador.
    input_mode = st.session_state.get("input_mode", "text")
    ai_backend = st.session_state.get("ai_backend", "hybrid")
    pregunta = None

    if input_mode == "voice":
        st.markdown("#### 🎙️ Hablá a GIANA")
        render_microphone_recorder(max_seconds=settings.featherless_stt_max_seconds)
        # El componente HTML envía el audio vía postMessage; Streamlit lo
        # captura como un valor de componente. Para esta primera versión,
        # el usuario debe copiar el texto transcripción o usar el chat_input
        # si la transcripción automática no llega.
        st.caption("Grabá tu pregunta (máx. 10 s). Si la transcripción no llega automáticamente, podés escribir abajo.")
        pregunta = st.chat_input("O escribí tu pregunta...")

        # Captura de audio vía Streamlit components (postMessage -> file_uploader fallback)
        # En una futura iteración, el grabador enviará el base64 directamente.
    else:
        pregunta = st.chat_input("¿Qué te gustaría conocer del geoparque?")

    if pregunta:
        response_mode = st.session_state.response_mode
        # El backend determina qué proveedor de embeddings usar.
        embedding_provider = "featherless" if ai_backend == "featherless" else "local"
        # 1) Mostramos y guardamos el mensaje del usuario.
        with st.chat_message("user"):
            st.markdown(pregunta)
        st.session_state.messages.append({"role": "user", "content": pregunta})

        # 2) Respuesta de GIANA en STREAMING (mejor velocidad percibida).
        with st.chat_message("assistant"):
            holder: dict = {}
            thinking = st.empty()
            thinking.markdown(render_thinking(), unsafe_allow_html=True)

            def response_chunks():
                first_chunk = True
                for chunk in stream_giana(pregunta, holder, embedding_provider=embedding_provider):
                    if first_chunk:
                        thinking.empty()
                        first_chunk = False
                    yield chunk

            if response_mode == "text":
                try:
                    respuesta = st.write_stream(response_chunks())
                except Exception as exc:  # noqa: BLE001 - blindaje de la UI
                    respuesta = "Uy, ocurrió un error inesperado. ¿Probamos de nuevo?"
                    holder["error"] = str(exc)
                    st.markdown(respuesta)
                finally:
                    thinking.empty()
            else:
                try:
                    respuesta = "".join(stream_giana(pregunta, holder, embedding_provider=embedding_provider))
                except Exception as exc:  # noqa: BLE001 - blindaje de la UI
                    respuesta = "Uy, ocurrió un error inesperado. ¿Probamos de nuevo?"
                    holder["error"] = str(exc)
                finally:
                    thinking.empty()

                preparing_voice = st.empty()
                preparing_voice.markdown(render_voice_preparing(), unsafe_allow_html=True)
                try:
                    audio_result = generate_speech(respuesta)
                except TTSClientError as exc:
                    preparing_voice.empty()
                    st.warning(voice_error_message(exc))
                    with st.expander("Ver respuesta en texto", expanded=True):
                        st.markdown(respuesta)
                else:
                    preparing_voice.empty()
                    st.markdown("#### 🔊 Respuesta de GIANA")
                    render_audio_player(audio_result, f"response-{len(st.session_state.messages)}")
                    with st.expander("Ver transcripción"):
                        st.markdown(respuesta)

            docs = holder.get("retrieved_docs", [])
            if holder.get("retrieval_warning"):
                st.info(holder["retrieval_warning"])
            render_sources(docs)

            if holder.get("error"):
                with st.expander("Detalles técnicos", expanded=False):
                    st.caption(holder["error"])

        # 3) Guardamos la respuesta en el historial.
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": respuesta,
                "docs": docs,
                "response_mode": response_mode,
            }
        )


if __name__ == "__main__":
    main()
