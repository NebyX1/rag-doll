"""start_ingest.py · Panel de ingesta de GIANA (Streamlit).

Permite, de forma gráfica:
- Subir archivos .txt, .md y .pdf (o usar la carpeta data/documents/).
- Ajustar tamaño de chunks y solapamiento.
- Previsualizar documentos y chunks estimados.
- Indexar en Qdrant con Qwen3-Embedding (CUDA) y barra de progreso.
- Ver estado de la colección (giana_qwen3_1024).
- Reindexar o vaciar la colección.
- Probar búsqueda semántica.

Ejecutar:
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

st.set_page_config(page_title="GIANA · Panel de Ingesta", page_icon="📥", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .giana-hero {
        background: linear-gradient(135deg, #1F3A5F 0%, #17A2B8 100%);
        padding: 2rem 2.2rem; border-radius: 18px; color: white;
        margin-bottom: 1.5rem; box-shadow: 0 10px 30px rgba(31,58,95,0.25);
    }
    .giana-hero h1 { color: white; margin: 0 0 .3rem 0; font-size: 2rem; }
    .giana-hero p  { color: #E6F0F7; margin: 0; font-size: 1.02rem; }
    </style>""",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="giana-hero">
        <h1>📥 Panel de Ingesta de GIANA</h1>
        <p>Indexá documentos del Geoparque Manantiales Serranos con Qwen3-Embedding
        (CUDA local, 1024 dim) en la colección Qdrant <code>{}</code>.</p>
    </div>""".format(settings.qdrant_collection),
    unsafe_allow_html=True,
)

# Sidebar: chunking + info del embedding
with st.sidebar:
    st.header("⚙️ Parámetros de troceado")
    chunk_size = st.slider("Tamaño del chunk (caracteres)", 300, 2000, 900, 50)
    overlap = st.slider("Solapamiento (caracteres)", 0, 500, 150, 10)
    if overlap >= chunk_size:
        st.warning("El solapamiento debería ser menor que el tamaño del chunk.")

    st.divider()
    st.header("🧠 Embedding (local GPU)")
    st.caption(f"**Modelo:** `{settings.embedding_model}`")
    st.caption(f"**Device:** CUDA")
    st.caption(f"**Dimensiones:** {settings.embedding_dimensions}")
    st.caption(f"**Batch:** {settings.embedding_batch_size}")
    st.caption(f"**Colección:** `{settings.qdrant_collection}`")
    st.caption(f"**Distancia:** Cosine")

    warnings = settings.validate()
    if warnings:
        st.warning("Revisa tu .env:\n\n- " + "\n- ".join(warnings))


def render_collection_status() -> dict:
    info = collection_info()
    estado = "✅ Activa" if info["exists"] else "⚠️ No creada"
    c1, c2, c3 = st.columns(3)
    c1.metric("Colección", info["name"])
    c2.metric("Fragmentos indexados", info["points"])
    c3.metric("Dimensión", info["vector_size"])
    st.caption(estado)
    return info


st.subheader("📊 Estado de la base de conocimiento (Qwen3 · 1024 dim)")
render_collection_status()
st.write("")


def documents_from_uploads(uploaded_files) -> tuple[list[dict], list[str]]:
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
            documentos.append({"text": texto, "source": archivo.name, "metadata": {"origin": "upload"}})
        except Exception as exc:
            errores.append(f"{archivo.name}: error al leer ({exc}).")
    return documentos, errores


def count_chunks(documents: list[dict]) -> int:
    return sum(len(chunk_text(d["text"], chunk_size=chunk_size, overlap=overlap)) for d in documents)


tab_subir, tab_carpeta, tab_admin, tab_probar = st.tabs(
    ["⬆️ Subir archivos", "📁 Carpeta local", "🛠️ Administrar", "🔎 Probar búsqueda"]
)

with tab_subir:
    st.markdown("#### Sube tus documentos")
    extensiones = ", ".join(sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS))
    st.caption(f"Formatos aceptados: **{extensiones}**")
    uploaded = st.file_uploader("Arrastra aquí tus archivos", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS], accept_multiple_files=True)
    if uploaded:
        docs, errores = documents_from_uploads(uploaded)
        for err in errores:
            st.warning(err)
        if docs:
            total_chunks = count_chunks(docs)
            cols = st.columns(2)
            cols[0].metric("Documentos válidos", len(docs))
            cols[1].metric("Chunks estimados", total_chunks)
            with st.expander("👀 Vista previa"):
                for d in docs:
                    st.markdown(f"**{d['source']}** · {len(d['text'])} caracteres")
                    st.caption(d["text"][:300] + "…")
            if st.button("🚀 Indexar archivos subidos", type="primary", key="ingest_upload"):
                barra = st.progress(0.0, text="Iniciando...")
                def on_progress(msg, frac):
                    barra.progress(min(max(frac, 0.0), 1.0), text=msg)
                try:
                    stats = ingest_documents(docs, chunk_size=chunk_size, overlap=overlap, progress=on_progress)
                    barra.progress(1.0, text="¡Listo!")
                    st.success(
                        f"Ingesta completada · {stats['documents']} documentos · "
                        f"{stats['chunks']} chunks · {stats['points']} puntos en '{stats['collection']}'."
                    )
                    st.balloons()
                except Exception as exc:
                    st.error(f"Error durante la ingesta: {exc}")

with tab_carpeta:
    st.markdown("#### Indexar desde la carpeta del proyecto")
    st.caption(f"Carpeta: `{DOCUMENTS_DIR}`")
    docs_carpeta = load_documents()
    if not docs_carpeta:
        st.info("No hay documentos en la carpeta. Coloca archivos en `data/documents/`.")
    else:
        total_chunks = count_chunks(docs_carpeta)
        cols = st.columns(2)
        cols[0].metric("Documentos encontrados", len(docs_carpeta))
        cols[1].metric("Chunks estimados", total_chunks)
        with st.expander("👀 Documentos detectados"):
            for d in docs_carpeta:
                st.markdown(f"**{d['source']}** · {len(d['text'])} caracteres")
        if st.button("🚀 Reindexar con Qwen3 Embedding", type="primary", key="ingest_folder"):
            barra = st.progress(0.0, text="Iniciando...")
            def on_progress(msg, frac):
                barra.progress(min(max(frac, 0.0), 1.0), text=msg)
            try:
                stats = ingest_documents(docs_carpeta, chunk_size=chunk_size, overlap=overlap, progress=on_progress)
                barra.progress(1.0, text="¡Listo!")
                st.success(
                    f"Ingesta completada · {stats['documents']} documentos · "
                    f"{stats['chunks']} chunks · {stats['points']} puntos."
                )
                st.balloons()
            except Exception as exc:
                st.error(f"Error durante la ingesta: {exc}")

with tab_admin:
    st.markdown("#### Administrar la colección")
    info = collection_info()
    st.write(f"Colección **{info['name']}** · {'activa' if info['exists'] else 'no creada'} · {info['points']} fragmentos.")
    confirmar = st.checkbox("Entiendo que esto borrará todos los fragmentos indexados.")
    if st.button("🗑️ Vaciar colección", disabled=not confirmar):
        try:
            reset_collection()
            st.success("La colección fue vaciada y recreada vacía.")
        except Exception as exc:
            st.error(f"No se pudo vaciar: {exc}")

with tab_probar:
    st.markdown("#### Probar la búsqueda semántica (Qwen3 + Qdrant)")
    consulta = st.text_input("Pregunta de prueba", placeholder="Ej: ¿Qué puedo visitar en Villa Serrana?")
    top_k = st.slider("Cantidad de resultados", 1, 10, settings.TOP_K)
    if consulta:
        with st.spinner("Buscando..."):
            try:
                docs, _ = retrieve_context(consulta, top_k=top_k)
            except Exception as exc:
                docs = []
                st.error(f"Error: {exc}")
        if not docs:
            st.info("No se encontraron fragmentos. ¿Ya indexaste documentos?")
        else:
            for i, d in enumerate(docs, start=1):
                st.markdown(f"**Resultado {i}** · `{d.get('source','desconocido')}` · similitud `{d.get('score',0):.3f}`")
                st.caption(d.get("text", "")[:400] + "…")
                st.divider()