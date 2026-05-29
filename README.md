# GIANA · Asistente de Viajes | Geoparque Manantiales Serranos

GIANA es una asistente conversacional **RAG** (Retrieval Augmented Generation)
especializada en el **Geoparque Manantiales Serranos** del departamento de
Lavalleja, Uruguay. Responde preguntas sobre atractivos, rutas, alojamiento,
historia y naturaleza del geoparque **solo** con información verificada que se
haya indexado previamente, evitando inventar datos.

## ¿Qué problema resuelve?

Permite a visitantes y turistas consultar, en lenguaje natural, información
sobre el geoparque: qué visitar, cómo llegar, qué hacer, la historia del lugar
y más, obteniendo respuestas basadas en documentos verificados.

## Stack

| Componente | Tecnología |
| --- | --- |
| Base de datos vectorial | **Qdrant** |
| Orquestación | **LangGraph** (StateGraph) |
| Modelo de lenguaje | **Ollama Cloud** (`deepseek-v4-flash:cloud`) |
| Embeddings | **FastEmbed ONNX** (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dim) |
| UI | **Streamlit** |

Los embeddings se generan localmente con **FastEmbed** (motor ONNX de Qdrant,
sin PyTorch). Liviano y apto para servidores CPU en producción.

## Estructura del proyecto

```
RAG-DOLL/
├── app.py                 # Interfaz Streamlit del chat (solo UI)
├── start_ingest.py        # Panel visual de ingesta (subir/indexar/probar)
├── .env                   # Variables de entorno (NO se versiona — ver .env.example)
├── .env.example           # Plantilla de variables requeridas
├── requirements.txt
├── README.md
│
├── docs/
│   ├── GIANA_Documentacion.pdf    # Documentación completa del proyecto (18 pág.)
│   └── generar_documentacion.py   # Script ReportLab que genera el PDF
│
├── giana/                 # Lógica del asistente
│   ├── config.py          # Configuración centralizada (.env)
│   ├── prompts.py         # Prompt del sistema y personalidad de GIANA
│   ├── state.py           # Estado del grafo (LangGraph)
│   ├── embeddings.py      # FastEmbed/ONNX (texto -> vectores, sin torch)
│   ├── qdrant_store.py    # Cliente y operaciones de Qdrant
│   ├── retriever.py       # Embeddings + búsqueda en Qdrant
│   ├── ollama_client.py   # Cliente de Ollama Cloud (streaming)
│   ├── guardrails.py      # Reglas deterministas (respuestas fijas)
│   ├── formatting.py      # Formateo de contexto y prompts
│   └── graph.py           # Flujo principal con LangGraph + stream_giana()
│
├── ingestion/             # Indexación de documentos
│   ├── load_documents.py  # Lee .txt / .md / .pdf
│   ├── extract.py         # Extrae texto (incluye PDF con pypdf)
│   ├── chunk_text.py      # Divide texto en chunks
│   └── ingest_to_qdrant.py# Lógica de ingesta + script CLI
│
└── data/
    └── documents/         # Aquí van tus .txt / .md / .pdf a indexar (no versionados)
```

## 1. Configurar el archivo `.env`

Copia `.env.example` a `.env` y completa los valores:

```bash
cp .env.example .env
```

Variables requeridas:

```env
OLLAMA_API_KEY=tu_api_key
OLLAMA_BASE_URL=https://ollama.com/api
OLLAMA_MODEL=deepseek-v4-flash:cloud

QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION_NAME=giana_documents

EMBEDDING_MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

> Valores por defecto si no se definen: `OLLAMA_BASE_URL=https://ollama.com/api`,
> `QDRANT_COLLECTION_NAME=giana_documents`,
> `EMBEDDING_MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
> `VECTOR_SIZE=384`, `TOP_K=5`.
>
> El proyecto también acepta los nombres `QDRANT_COLLECTION` y `EMBEDDING_MODEL`
> por compatibilidad con `.env` previos.

**Nunca** subas tu `.env` al repositorio (ya está en `.gitignore`).

## 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

## 3. Cargar documentos

Coloca tus archivos `.txt`, `.md` o `.pdf` dentro de `data/documents/`.

## 4. Ejecutar la ingesta (indexar en Qdrant)

**Opción A · Panel visual (recomendado):**

```bash
streamlit run start_ingest.py
```

Sube archivos `.txt` / `.md` / `.pdf`, ajusta el troceado con deslizadores,
indexa con un clic, revisa el estado de la colección y prueba la búsqueda
semántica.

**Opción B · Por consola:**

```bash
python -m ingestion.ingest_to_qdrant
```

Verás en consola: documentos encontrados, chunks generados, colección usada y
puntos subidos.

## 5. Correr la aplicación

```bash
streamlit run app.py
```

Abre el navegador, escribe tu pregunta y GIANA recuperará el contexto desde
Qdrant, orquestará el flujo con LangGraph y generará la respuesta con Ollama Cloud.

## Flujo interno (LangGraph)

```
START
  -> normalize        (limpia la pregunta)
  -> fixed_answer     (¿respuesta fija de identidad?)
        ├─ sí -> END
        └─ no -> retrieve
  -> retrieve         (búsqueda semántica en Qdrant)
  -> generate         (respuesta con Ollama Cloud)
  -> END
```

## Notas

- Requiere un **Qdrant** accesible (local con Docker o Qdrant Cloud).
- La primera ejecución descarga el modelo de embeddings (puede tardar un par de minutos).
- Los documentos en `data/documents/` no se versionan — coloca tus propios archivos `.txt`, `.md` o `.pdf` y ejecuta la ingesta.
- La documentación completa del proyecto está en [docs/GIANA_Documentacion.pdf](docs/GIANA_Documentacion.pdf).
