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
| Inferencia del LLM | **Featherless AI** |
| Modelo base actual | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` (configurado en `.env`) |
| Voz preparada | **Featherless AI** con `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |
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
│   ├── ai_client_config.py# Cliente de IA para Featherless (streaming)
│   ├── tts_client.py      # Estado e interfaz TTS de Featherless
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
    ├── documents/         # Aquí van tus .txt / .md / .pdf a indexar (no versionados)
    └── voices/            # Referencias privadas opcionales para la voz de GIANA
```

## 1. Configurar el archivo `.env`

Copia `.env.example` a `.env` y completa los valores:

```bash
cp .env.example .env
```

Variables requeridas:

```env
FEATHERLESS_API_KEY=
FEATHERLESS_BASE_URL=https://api.featherless.ai/v1
FEATHERLESS_MODEL_BASE=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
FEATHERLESS_MODEL_TOOLS=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
FEATHERLESS_MODEL_FALLBACK=
AI_TEMPERATURE=0.2
AI_MAX_TOKENS=2048
AI_TOP_P=0.9
GIANA_APP_NAME=GIANA
GIANA_APP_URL=

TTS_ENABLED=true
FEATHERLESS_MODEL_TTS=Qwen/Qwen3-TTS-12Hz-1.7B-Base
FEATHERLESS_TTS_VOICE=Serena
TTS_LANGUAGE=Spanish
TTS_DEFAULT_RESPONSE_MODE=text
TTS_OUTPUT_FORMAT=wav
TTS_TIMEOUT_SECONDS=120
TTS_REFERENCE_AUDIO_PATH=data/voices/giana_reference.wav
TTS_REFERENCE_TEXT_PATH=data/voices/giana_reference.txt

QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION_NAME=giana_documents

EMBEDDING_MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

> `FEATHERLESS_API_KEY`, `FEATHERLESS_BASE_URL` y `FEATHERLESS_MODEL_BASE` son
> obligatorias para generar respuestas. `FEATHERLESS_MODEL_TOOLS` y
> `FEATHERLESS_MODEL_FALLBACK` quedan preparados para una evolución futura y no
> se usan en el flujo actual. Los valores por defecto del RAG son
> `QDRANT_COLLECTION_NAME=giana_documents`,
> `EMBEDDING_MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
> `VECTOR_SIZE=384`, `TOP_K=8`.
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
Qdrant, orquestará el flujo con LangGraph y generará la respuesta con Featherless AI.

## Flujo interno (LangGraph)

```
START
  -> normalize        (limpia la pregunta)
  -> fixed_answer     (¿respuesta fija de identidad?)
        ├─ sí -> END
        └─ no -> retrieve
  -> retrieve         (búsqueda semántica en Qdrant)
  -> generate         (respuesta con Featherless AI)
  -> END
```

## Notas

- Requiere un **Qdrant** accesible (local con Docker o Qdrant Cloud). Si usas
  `QDRANT_URL=http://localhost:6333`, el servicio debe estar iniciado y escuchar
  en ese puerto. Si no está disponible, el chat continúa con Featherless, sin
  fuentes documentales, y muestra una advertencia discreta.
- La inferencia se realiza con **Featherless AI** usando el valor de
  `FEATHERLESS_MODEL_BASE`. Para cambiar de modelo, modifica únicamente esa
  variable en `.env` y reinicia Streamlit; no hace falta cambiar Python.
- La interfaz permite elegir **Texto** o **Voz**. Nemotron genera siempre el
  contenido; el modelo TTS solo debe transformarlo en audio. La selección se
  conserva durante la sesión.
- El modelo TTS se configura con `FEATHERLESS_MODEL_TTS`. La carpeta
  `data/voices/` está reservada para `giana_reference.wav` y
  `giana_reference.txt`; el texto debe transcribir exactamente el audio. Estos
  recursos son privados y no se versionan.
- El modo Voz usa `POST /v1/audio/speech` de Featherless. Nemotron genera el
  contenido y `FEATHERLESS_MODEL_TTS` únicamente lo sintetiza. La voz se toma
  de `FEATHERLESS_TTS_VOICE`; cambia su valor y reinicia Streamlit para probar
  otra voz disponible, por ejemplo `Vivian`, `Sohee` u `Ono_anna`.
- El audio se mantiene en memoria para la respuesta actual y se reproduce con
  un reproductor HTML5. Si el navegador bloquea autoplay, el control Play queda
  disponible. Si TTS falla, GIANA conserva la transcripción sin repetir Nemotron.
- `giana.ai_client_config.validate_model_availability()` consulta y cachea el
  estado del modelo al iniciar la aplicación. Si la red falla, muestra una
  advertencia sin impedir el arranque. `get_plan_details()` permite consultar
  bajo demanda los límites del plan.
- La primera ejecución descarga el modelo de embeddings (puede tardar un par de minutos).
- Los documentos en `data/documents/` no se versionan — coloca tus propios archivos `.txt`, `.md` o `.pdf` y ejecuta la ingesta.
- La documentación completa del proyecto está en [docs/GIANA_Documentacion.pdf](docs/GIANA_Documentacion.pdf).
