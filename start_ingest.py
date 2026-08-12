"""
start_ingest.py
===============

Panel visual de ingesta de documentos de GIANA (Streamlit).

Permite, de forma 100% gráfica:
- Subir archivos .txt, .md y .pdf (o usar la carpeta data/documents/).
- Ajustar el tamaño de los chunks y el solapamiento con deslizadores.
- Previsualizar cuántos documentos y chunks se generarán.
- Indexar todo en Qdrant con una barra de progreso.
- Ver el estado de la colección (cantidad de puntos).
- Reindexar o vaciar la colección (con confirmación).
- Probar una búsqueda semántica para validar que el RAG funciona.

Ejecuta este panel con:
    streamlit run start_ingest.py
"""

from __future__ import annotations

import streamlit as st

from giana.config import settings
from giana.qdrant_store import collection_info, reset_collection
from giana.retriever import retrieve_context
from ingestion.chunk_text import chunk_text
from ingestion.extract import SUPPORTED_EXTENSIONS, extract_text_from_bytes, is_supported
from ingestion.ingest_to_qdrant import ingest_documents
from ingestion.load_documents import DOCUMENTS_DIR, load_documents

# -------------------------------------------------------------------------
# Configuración de la página + estilos
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="GIANA · Panel de Ingesta",
    page_icon="📥",
    layout="wide",
)

# CSS personalizado para un look más cuidado (tarjetas, métricas, botones).
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }

    .giana-hero {
        background: linear-gradient(135deg, #1F3A5F 0%, #17A2B8 100%);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(31,58,95,0.25);
    }
    .giana-hero h1 { color: white; margin: 0 0 .3rem 0; font-size: 2rem; }
    .giana-hero p  { color: #E6F0F7; margin: 0; font-size: 1.02rem; }

    .giana-card {
        background: #FFFFFF;
        border: 1px solid #E4EAF1;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 4px 14px rgba(31,58,95,0.06);
        height: 100%;
    }
    .giana-metric-label { color:#6B7A90; font-size:.82rem; text-transform:uppercase; letter-spacing:.04em; }
    .giana-metric-value { color:#1F3A5F; font-size:2.1rem; font-weight:700; line-height:1.1; }
    .giana-pill {
        display:inline-block; padding:.18rem .7rem; border-radius:999px;
        font-size:.78rem; font-weight:600;
    }
    .pill-ok   { background:#E5F6EC; color:#2E8B57; }
    .pill-warn { background:#FDECEA; color:#C0392B; }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1F3A5F 0%, #17A2B8 100%);
        border: none; border-radius: 10px; font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------------
# Cabecera
# -------------------------------------------------------------------------
st.markdown(
    """
    <div class="giana-hero">
        <h1>📥 Panel de Ingesta de GIANA</h1>
        <p>Subí documentos sobre el Geoparque Manantiales Serranos (lugares, paseos,
        naturaleza, geología, gastronomía) y alimentá la base de conocimiento (Qdrant)
        que usa GIANA para responder con información verificada.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------------
# Sidebar: configuración de chunking
# -------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Parámetros de troceado")
    st.caption(
        "Los documentos se parten en fragmentos (chunks) antes de indexarse. "
        "Trozos más pequeños = búsquedas más precisas; el solapamiento evita "
        "cortar ideas por la mitad."
    )
    chunk_size = st.slider("Tamaño del chunk (caracteres)", 300, 2000, 900, 50)
    overlap = st.slider("Solapamiento (caracteres)", 0, 500, 150, 10)

    if overlap >= chunk_size:
        st.warning("El solapamiento debería ser menor que el tamaño del chunk.")

    st.divider()
    st.header("🧠 Proveedor de embeddings")
    embedding_provider = st.selectbox(
        "Proveedor",
        options=["local", "featherless"],
        format_func={"local": "⚙️ FastEmbed local", "featherless": "☁️ Featherless (Qwen3-0.6B)"}.get,
        index=0,
    )
    if embedding_provider == "featherless":
        st.caption(f"Modelo: `{settings.featherless_model_embedding or 'no configurado'}`")
        st.caption(f"Dimensiones: **{settings.featherless_embedding_dimensions}**")
        st.caption(f"Colección: **{settings.QDRANT_COLLECTION_FEATHERLESS}**")
    else:
        st.caption(f"Embeddings: `{settings.EMBEDDING_MODEL_NAME}`")
        st.caption(f"Dimensiones: **{settings.VECTOR_SIZE}**")
        st.caption(f"Colección: **{settings.QDRANT_COLLECTION_NAME}**")

    # Avisos de configuración del .env (sin revelar claves).
    warnings = settings.validate()
    if warnings:
        st.warning("Revisa tu .env:\n\n- " + "\n- ".join(warnings))


# -------------------------------------------------------------------------
# Estado de la colección (métricas)
# -------------------------------------------------------------------------
def render_collection_status() -> dict:
    """Muestra tarjetas con el estado actual de Qdrant. Devuelve la info."""
    info = collection_info()
    estado_pill = (
        '<span class="giana-pill pill-ok">Activa</span>'
        if info["exists"]
        else '<span class="giana-pill pill-warn">No creada</span>'
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="giana-card"><div class="giana-metric-label">Colección</div>'
            f'<div class="giana-metric-value" style="font-size:1.3rem">{info["name"]}</div>'
            f'{estado_pill}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="giana-card"><div class="giana-metric-label">Fragmentos indexados</div>'
            f'<div class="giana-metric-value">{info["points"]}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="giana-card"><div class="giana-metric-label">Dimensión del vector</div>'
            f'<div class="giana-metric-value">{info["vector_size"]}</div></div>',
            unsafe_allow_html=True,
        )
    return info


st.subheader("📊 Estado de la base de conocimiento")

# Estado de la colección local (FastEmbed)
st.markdown("**⚙️ FastEmbed local**")
render_collection_status()

# Estado de la colección Featherless (Qwen3-Embedding)
st.markdown("**☁️ Featherless (Qwen3-Embedding)**")
featherless_info = collection_info(
    collection_name=settings.QDRANT_COLLECTION_FEATHERLESS,
    vector_size=settings.featherless_embedding_dimensions,
)
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Colección Featherless", featherless_info["name"])
with c2:
    st.metric("Puntos", featherless_info["points"])
with c3:
    st.metric("Dimensiones", featherless_info["vector_size"])
if not featherless_info["exists"]:
    st.caption("⚠️ La colección Featherless todavía no está indexada.")
st.write("")


# -------------------------------------------------------------------------
# Helpers de lectura de archivos subidos
# -------------------------------------------------------------------------
def documents_from_uploads(uploaded_files) -> tuple[list[dict], list[str]]:
    """
    Convierte los archivos subidos en documentos {text, source, metadata}.

    Devuelve (documentos_ok, errores). Cada error es un mensaje legible.
    """
    documentos: list[dict] = []
    errores: list[str] = []

    for archivo in uploaded_files:
        if not is_supported(archivo.name):
            errores.append(f"{archivo.name}: formato no soportado.")
            continue
        try:
            datos = archivo.getvalue()
            texto = extract_text_from_bytes(archivo.name, datos).strip()
            if not texto:
                errores.append(f"{archivo.name}: no se pudo extraer texto (¿PDF escaneado?).")
                continue
            documentos.append(
                {
                    "text": texto,
                    "source": archivo.name,
                    "metadata": {"origin": "upload"},
                }
            )
        except Exception as exc:  # noqa: BLE001
            errores.append(f"{archivo.name}: error al leer ({exc}).")

    return documentos, errores


def count_chunks(documents: list[dict]) -> int:
    """Cuenta cuántos chunks se generarían con los parámetros actuales."""
    total = 0
    for doc in documents:
        total += len(chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap))
    return total


# -------------------------------------------------------------------------
# Pestañas: Subir archivos · Carpeta local · Administrar · Probar
# -------------------------------------------------------------------------
tab_subir, tab_carpeta, tab_admin, tab_probar = st.tabs(
    ["⬆️ Subir archivos", "📁 Carpeta local", "🛠️ Administrar", "🔎 Probar búsqueda"]
)


# ---- TAB 1: SUBIR ARCHIVOS ----------------------------------------------
with tab_subir:
    st.markdown("#### Sube tus documentos")
    extensiones = ", ".join(sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS))
    st.caption(f"Formatos aceptados: **{extensiones}**")

    uploaded = st.file_uploader(
        "Arrastra aquí tus archivos o haz clic para seleccionarlos",
        type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )

    if uploaded:
        docs, errores = documents_from_uploads(uploaded)

        if errores:
            for err in errores:
                st.warning(err)

        if docs:
            total_chunks = count_chunks(docs)
            cols = st.columns(2)
            cols[0].metric("Documentos válidos", len(docs))
            cols[1].metric("Chunks estimados", total_chunks)

            with st.expander("👀 Vista previa de los documentos"):
                for d in docs:
                    st.markdown(f"**{d['source']}** · {len(d['text'])} caracteres")
                    st.caption(d["text"][:300] + ("…" if len(d["text"]) > 300 else ""))

            if st.button("🚀 Indexar archivos subidos", type="primary", key="ingest_upload"):
                barra = st.progress(0.0, text="Iniciando...")

                def on_progress(msg: str, frac: float) -> None:
                    barra.progress(min(max(frac, 0.0), 1.0), text=msg)

                try:
                    stats = ingest_documents(
                        docs,
                        chunk_size=chunk_size,
                        overlap=overlap,
                        progress=on_progress,
                        embedding_provider=embedding_provider,
                    )
                    barra.progress(1.0, text="¡Listo!")
                    st.success(
                        f"Ingesta completada · {stats['documents']} documentos · "
                        f"{stats['chunks']} chunks · {stats['points']} puntos en "
                        f"'{stats['collection']}'."
                    )
                    st.balloons()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Ocurrió un error durante la ingesta: {exc}")


# ---- TAB 2: CARPETA LOCAL -----------------------------------------------
with tab_carpeta:
    st.markdown("#### Indexar desde la carpeta del proyecto")
    st.caption(f"Carpeta: `{DOCUMENTS_DIR}`")

    docs_carpeta = load_documents()
    if not docs_carpeta:
        st.info(
            "No hay documentos en la carpeta. Coloca archivos .txt, .md o .pdf en "
            f"`{DOCUMENTS_DIR}` y vuelve a entrar a esta pestaña."
        )
    else:
        total_chunks = count_chunks(docs_carpeta)
        cols = st.columns(2)
        cols[0].metric("Documentos encontrados", len(docs_carpeta))
        cols[1].metric("Chunks estimados", total_chunks)

        with st.expander("👀 Documentos detectados"):
            for d in docs_carpeta:
                st.markdown(f"**{d['source']}** · {len(d['text'])} caracteres")

        if st.button("🚀 Indexar carpeta local", type="primary", key="ingest_folder"):
            barra = st.progress(0.0, text="Iniciando...")

            def on_progress(msg: str, frac: float) -> None:
                barra.progress(min(max(frac, 0.0), 1.0), text=msg)

            try:
                stats = ingest_documents(
                    docs_carpeta,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    progress=on_progress,
                    embedding_provider=embedding_provider,
                )
                barra.progress(1.0, text="¡Listo!")
                st.success(
                    f"Ingesta completada · {stats['documents']} documentos · "
                    f"{stats['chunks']} chunks · {stats['points']} puntos."
                )
                st.balloons()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ocurrió un error durante la ingesta: {exc}")


# ---- TAB 3: ADMINISTRAR -------------------------------------------------
with tab_admin:
    st.markdown("#### Administrar la colección")
    st.caption(
        "Vaciar la colección elimina TODOS los fragmentos indexados. Úsalo solo si "
        "quieres reindexar desde cero."
    )
    info = collection_info()
    st.write(
        f"Colección **{info['name']}** · "
        f"{'activa' if info['exists'] else 'no creada'} · "
        f"{info['points']} fragmentos."
    )

    confirmar = st.checkbox("Entiendo que esto borrará todos los fragmentos indexados.")
    if st.button("🗑️ Vaciar colección", disabled=not confirmar):
        try:
            reset_collection()
            st.success("La colección fue vaciada y recreada vacía.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"No se pudo vaciar la colección: {exc}")


# ---- TAB 4: PROBAR BÚSQUEDA ---------------------------------------------
with tab_probar:
    st.markdown("#### Probar la búsqueda semántica")
    st.caption(
        "Escribe una pregunta y comprueba qué fragmentos recupera GIANA desde Qdrant. "
        "Esto valida que la ingesta funcionó."
    )
    consulta = st.text_input("Pregunta de prueba", placeholder="Ej: ¿Qué puedo visitar en Villa Serrana?")
    top_k = st.slider("Cantidad de resultados", 1, 10, settings.TOP_K)

    if consulta:
        with st.spinner("Buscando..."):
            try:
                docs, _ = retrieve_context(consulta, top_k=top_k)
            except Exception as exc:  # noqa: BLE001
                docs = []
                st.error(f"Error en la búsqueda: {exc}")

        if not docs:
            st.info("No se encontraron fragmentos. ¿Ya indexaste documentos?")
        else:
            for i, d in enumerate(docs, start=1):
                score = d.get("score", 0.0)
                st.markdown(
                    f"**Resultado {i}** · fuente: `{d.get('source', 'desconocido')}` · "
                    f"similitud: `{score:.3f}`"
                )
                st.caption(d.get("text", "")[:400] + "…")
                st.divider()
