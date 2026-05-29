"""
app.py
======

Interfaz de usuario de GIANA con Streamlit.

GIANA es una **asistente de viajes** del Geoparque Manantiales Serranos
(Lavalleja, Uruguay).

IMPORTANTE: este archivo solo se ocupa de la UI. Toda la lógica (embeddings,
Qdrant, prompts, LangGraph, Ollama) vive en el paquete `giana`. Aquí únicamente
llamamos a `stream_giana(...)` y mostramos el resultado.

Ejecuta la app con:
    streamlit run app.py
"""

import streamlit as st

from giana.config import settings
from giana.graph import stream_giana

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
            "- Conversa con **Ollama Cloud**."
        )

        # Advertencias de configuración (sin revelar claves).
        warnings = settings.validate()
        if warnings:
            st.warning("Revisá tu archivo .env:\n\n- " + "\n- ".join(warnings))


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


# -------------------------------------------------------------------------
# Aplicación principal
# -------------------------------------------------------------------------
def main() -> None:
    inject_styles()
    render_sidebar()
    init_history()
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

    # Mensaje de bienvenida solo si no hay conversación todavía.
    if not st.session_state.messages:
        st.info(
            "¡Hola! Soy **GIANA** 🌄 ¿Estás pensando una escapada por el "
            "Geoparque Manantiales Serranos? Preguntame por paseos, itinerarios, "
            "naturaleza o gastronomía de la región."
        )

    render_history()

    # Caja de entrada estilo chat.
    pregunta = st.chat_input("¿Qué te gustaría conocer del geoparque?")

    if pregunta:
        # 1) Mostramos y guardamos el mensaje del usuario.
        with st.chat_message("user"):
            st.markdown(pregunta)
        st.session_state.messages.append({"role": "user", "content": pregunta})

        # 2) Respuesta de GIANA en STREAMING (mejor velocidad percibida).
        with st.chat_message("assistant"):
            holder: dict = {}
            try:
                respuesta = st.write_stream(stream_giana(pregunta, holder))
            except Exception as exc:  # noqa: BLE001 - blindaje de la UI
                respuesta = "Uy, ocurrió un error inesperado. ¿Probamos de nuevo?"
                holder["error"] = str(exc)
                st.markdown(respuesta)

            docs = holder.get("retrieved_docs", [])
            render_sources(docs)

            if holder.get("error"):
                st.caption(f"⚠️ Detalle técnico: {holder['error']}")

        # 3) Guardamos la respuesta en el historial.
        st.session_state.messages.append(
            {"role": "assistant", "content": respuesta, "docs": docs}
        )


if __name__ == "__main__":
    main()
