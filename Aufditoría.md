# Aufditoría.md · Radiografía completa del proyecto `rag-doll` (GIANA)

> **Naturaleza del documento:** auditoría técnica y arquitectónica.
> **Modo:** solo lectura. No se modificó código, no se refactorizó nada, no se instalaron dependencias.
> **Fuentes:** lectura directa del código y de los archivos de configuración del repositorio.
> **Aclaración:** cuando una afirmación se basa en inferencia a partir del código, se marca como *(inferencia)*.

---

## 0. Tabla de contenidos

1. [Resumen ejecutivo](#1-resumen-ejecutivo)
2. [Descripción general del proyecto](#2-descripción-general-del-proyecto)
3. [Stack tecnológico](#3-stack-tecnológico)
4. [Arquitectura](#4-arquitectura)
5. [Estructura del repositorio](#5-estructura-del-repositorio)
6. [Backend (paquete `giana` + ingesta)](#6-backend-paquete-giana--ingesta)
7. [Frontend (interfaces Streamlit)](#7-frontend-interfaces-streamlit)
8. [Modelo de datos](#8-modelo-de-datos)
9. [Autenticación y seguridad](#9-autenticación-y-seguridad)
10. [Flujos principales](#10-flujos-principales)
11. [Dependencias](#11-dependencias)
12. [Calidad del código](#12-calidad-del-código)
13. [Performance](#13-performance)
14. [Escalabilidad](#14-escalabilidad)
15. [Observabilidad](#15-observabilidad)
16. [Testing](#16-testing)
17. [Deuda técnica detectada](#17-deuda-técnica-detectada)
18. [Posibles bugs](#18-posibles-bugs)
19. [Fortalezas de la arquitectura](#19-fortalezas-de-la-arquitectura)
20. [Mapa mental del proyecto](#20-mapa-mental-del-proyecto)
21. [Tabla final de hallazgos](#21-tabla-final-de-hallazgos)

---

## 1. Resumen ejecutivo

**Qué es el sistema.** `rag-doll` es un asistente conversacional RAG (Retrieval-Augmented Generation) llamado **GIANA**, especializado en el **Geoparque Manantiales Serranos** (departamento de Lavalleja, Uruguay). Su propósito es responder preguntas de visitantes y turistas sobre atractivos, itinerarios, geología, gastronomía y cultura del geoparque, apoyándose **exclusivamente** en documentos previamente indexados (`app.py:1-16`, `README.md:1-14`).

**Tecnologías principales.**

| Capa | Tecnología | Evidencia |
| --- | --- | --- |
| Interfaz de usuario | Streamlit | `requirements.txt:1`, `app.py:18`, `start_ingest.py:22` |
| Orquestación RAG | LangGraph (`StateGraph`) | `giana/graph.py:26`, `requirements.txt:5` |
| Modelo de lenguaje | Ollama Cloud (HTTP `POST /api/chat`) | `giana/ollama_client.py:30-43` |
| Embeddings | FastEmbed (ONNX, `paraphrase-multilingual-MiniLM-L12-v2`, 384 dim) | `giana/embeddings.py:23-36`, `requirements.txt:4` |
| Base vectorial | Qdrant (cliente Python) | `giana/qdrant_store.py:22-39` |
| Extracción PDF | `pypdf` | `ingestion/extract.py:41-53`, `requirements.txt:9` |
| Generación de PDF de docs | `reportlab` | `docs/generar_documentacion.py:25-42` |

**Organización.** Es un **monolito Python** estructurado en dos paquetes internos (`giana/` para la lógica del asistente, `ingestion/` para la carga de documentos) y dos aplicaciones Streamlit (`app.py` para el chat, `start_ingest.py` para la carga). Toda la configuración se centraliza en `giana/config.py` y se carga desde un archivo `.env` en la raíz.

**Arquitectura (alto nivel).**

```
Usuario
  └──> Streamlit (app.py)
        └──> giana.graph.stream_giana()
              ├── normalize (giana.guardrails)
              ├── fixed_answer (giana.guardrails / giana.prompts)
              ├── retrieve (giana.embeddings + giana.qdrant_store + giana.retriever)
              └── generate (giana.ollama_client + giana.formatting + giana.prompts)
                                          │
                                          ├──> FastEmbed (ONNX local)
                                          ├──> Qdrant (local o cloud)
                                          └──> Ollama Cloud (HTTPS)
```

**Módulos principales.**

- `giana/config.py`: carga `.env`, valida variables, expone `settings`.
- `giana/embeddings.py`: embedding individual y por lotes.
- `giana/qdrant_store.py`: cliente, `ensure_collection_exists`, `upsert_documents`, `search_similar`, `count_points`, `collection_info`, `reset_collection`.
- `giana/retriever.py`: orquesta `embed_text` + `search_similar` + filtro de score + `format_context`.
- `giana/ollama_client.py`: cliente HTTP a Ollama, en modo sincrónico y streaming.
- `giana/guardrails.py`: normalización y respuestas fijas deterministas.
- `giana/formatting.py`: armado del contexto y del prompt de usuario.
- `giana/prompts.py`: `SYSTEM_PROMPT`, `FIXED_ANSWER_GIANA`, `FALLBACK_ANSWER`.
- `giana/state.py`: `GianaState` (TypedDict) compartido por el grafo.
- `giana/graph.py`: `StateGraph` con cuatro nodos (`normalize`, `fixed_answer`, `retrieve`, `generate`), y dos puertas de entrada (`ask_giana`, `stream_giana`).
- `ingestion/`: lectura de `.txt`/`.md`/`.pdf`, chunking y upsert en Qdrant.
- `app.py` y `start_ingest.py`: dos frontends Streamlit.
- `docs/generar_documentacion.py`: genera el PDF de documentación del proyecto.

**Estado técnico general.** El código es **legible, modular y con responsabilidades claras**; sigue una arquitectura por capas muy razonable para un proyecto RAG de esta escala. No hay tests automatizados, no hay métricas, no hay autenticación de usuarios, no hay CI/CD y la seguridad depende enteramente del despliegue (no expone `OLLAMA_API_KEY` en el código ni en logs, pero no hay rate limiting ni cifrado en tránsito obligatorio más allá de HTTPS al proveedor externo). El sistema es un **prototipo maduro / producto interno**, no un SaaS multi-tenant.

**Principales fortalezas.**

- Separación clara de responsabilidades en paquetes pequeños y muy cohesivos.
- Configuración centralizada y validada con valores por defecto sensatos.
- Flujo RAG determinista y trazable a través de un grafo explícito.
- Embeddings locales (sin GPU ni PyTorch), bajo costo operativo.
- Streaming de la respuesta para mejorar la latencia percibida.
- Ingesta con UI y CLI, con manejo de errores y barra de progreso.

**Principales riesgos.**

- **ALTO**: no existe autenticación ni control de acceso; cualquier persona con acceso a la URL de Streamlit puede usar el sistema (y consumir la API de Ollama, con costo).
- **MEDIO**: el sistema no implementa rate limiting ni control de tamaño máximo de subida en `start_ingest.py` (puede recibir archivos arbitrariamente grandes).
- **MEDIO**: sin tests automatizados; los refactores futuros son riesgosos.
- **MEDIO**: el `SYSTEM_PROMPT` (≈ 60 líneas en `giana/prompts.py`) está acoplado a la marca y al dominio del geoparque; cualquier migración temática exige reescribirlo.
- **BAJO**: dependencia del modelo en la nube de Ollama; caída del proveedor ⇒ indisponibilidad total del chatbot.
- **BAJO**: la primera descarga del modelo de embeddings es grande y puede sorprender al usuario.

---

## 2. Descripción general del proyecto

**Qué es.** GIANA es un asistente de viajes conversacional que responde preguntas en lenguaje natural sobre el Geoparque Manantiales Serranos (Lavalleja, Uruguay). Está construido como una aplicación RAG: cuando el usuario pregunta, el sistema busca fragmentos relevantes en una base vectorial (Qdrant) y se los entrega como contexto a un modelo de lenguaje (Ollama Cloud) para que redacte una respuesta natural. *(Fuente: `app.py:1-16`, `README.md:1-14`.)*

**Qué problema intenta resolver.** Centralizar y democratizar el acceso a información verificada del geoparque sin necesidad de que un operador humano responda. El sistema promete explícitamente "no inventar" datos concretos que no estén en los documentos indexados (`giana/prompts.py:60-64`).

**Para qué tipo de usuario parece estar diseñado.** Visitantes y turistas que consultan información antes o durante un viaje. El estilo de la interfaz, el español rioplatense y la barra lateral que recomienda paseos por Minas, Villa Serrana, Cerro Arequita, Salto del Penitente (`app.py:107-129`) sugieren un público final no técnico. El panel `start_ingest.py` está orientado a un **administrador/operador** que carga y mantiene la base de conocimiento.

**Funcionalidades principales.**

1. Chat conversacional en lenguaje natural con respuesta en streaming (`app.py:204-231`, `giana/graph.py:193-250`).
2. Búsqueda semántica sobre documentos indexados (`giana/retriever.py:20-63`, `giana/qdrant_store.py:121-153`).
3. Panel visual de ingesta con carga de archivos `.txt`/`.md`/`.pdf`, ajuste de chunking, previsualización, indexación, vaciado y prueba de búsqueda (`start_ingest.py` completo).
4. Ingesta por CLI: `python -m ingestion.ingest_to_qdrant` (`ingestion/ingest_to_qdrant.py:124-156`).
5. Respuestas fijas deterministas para preguntas de identidad (`giana/guardrails.py:47-70`).
6. Historial de conversación en `st.session_state` (`app.py:140-163`).
7. Visualización de fuentes utilizadas en la respuesta (`app.py:146-156`).
8. Generación de un PDF de documentación del proyecto (`docs/generar_documentacion.py`).

**Flujo general del usuario final.**

1. El visitante abre la URL de Streamlit (`app.py`).
2. Escribe una pregunta en el chat.
3. El sistema normaliza la pregunta; si es de identidad, devuelve una respuesta fija; si no, busca contexto en Qdrant.
4. El sistema redacta una respuesta con el modelo de Ollama y la muestra escribiéndose en vivo.
5. Debajo de la respuesta se listan las fuentes (documento + fragmento).

**Objetivos del sistema (inferencia a partir de código y prompts).** Brindar respuestas naturales, honestas y ancladas en información verificada; minimizar alucinaciones; ofrecer una experiencia de chat rápida y cálida; permitir al equipo del geoparque mantener la base de conocimiento de forma autónoma mediante una UI de ingesta.

---

## 3. Stack tecnológico

### 3.1 Frontend

| Aspecto | Tecnología / decisión | Evidencia |
| --- | --- | --- |
| Framework | **Streamlit** (aplicación de página única + panel admin) | `requirements.txt:1`, `app.py:18` |
| Lenguaje | **Python 3** (estilo `from __future__ import annotations`) | `giana/config.py:16` y resto del repo |
| Estilos | CSS inyectado vía `st.markdown(..., unsafe_allow_html=True)` | `app.py:36-81`, `start_ingest.py:42-82` |
| Estado de UI | `st.session_state` (mensajes y modelo precargado) | `app.py:140-163`, `app.py:87-98` |
| Routing | No hay router explícito; cada `.py` es una app Streamlit independiente | `app.py`, `start_ingest.py` |
| Formularios | `st.file_uploader`, `st.slider`, `st.text_input`, `st.checkbox`, `st.button` | `start_ingest.py:226-231`, `111-115`, `332-338` |
| Caché | `st.cache_resource` para precalentar el modelo de embeddings | `app.py:87-98` |
| Visualización de fuentes | `st.expander` + `st.caption` | `app.py:150-155` |
| Streaming | `st.write_stream` sobre un generador Python | `app.py:216` |

> No hay SPA, ni React, ni bundler, ni librería de componentes. Toda la "UI" es Streamlit.

### 3.2 Backend

> Aunque técnicamente Streamlit ejecuta el código, el código del backend vive en el paquete `giana/` y en el script `ingestion/`. Se lo documenta como "backend" para reflejar la separación de responsabilidades.

| Aspecto | Tecnología / decisión | Evidencia |
| --- | --- | --- |
| Framework | **No hay framework web** (no es FastAPI/Flask/Django); la "API" la expone Streamlit directamente | — |
| Lenguaje | Python 3 (`from __future__ import annotations`, `TypedDict`, type hints modernos) | `giana/state.py:18` |
| Orquestación | **LangGraph** (`StateGraph`, nodos, aristas condicionales) | `giana/graph.py:26`, `requirements.txt:5` |
| HTTP externo | `requests` (cliente de Ollama) | `giana/ollama_client.py:18`, `requirements.txt:6` |
| Validación | Pydantic **está** en `requirements.txt` pero **no se usa** explícitamente en el código | `requirements.txt:7`; búsqueda sin resultados de uso |
| Serialización | Diccionarios Python; JSON solo en wire con Ollama (`json.loads`) | `giana/ollama_client.py:146` |
| Tareas en background | No hay (procesamiento en request/response de Streamlit) | — |
| WebSockets | No | — |
| Generación de PDF | `reportlab` (para `GIANA_Documentacion.pdf`) | `docs/generar_documentacion.py:25-42`, `requirements.txt:10` |
| Procesamiento de texto | `pypdf` para extracción de PDFs | `ingestion/extract.py:41-53` |
| Cliente Qdrant | `qdrant-client` oficial | `giana/qdrant_store.py:22-23` |
| Embeddings | `fastembed` (Qdrant) — modelo `paraphrase-multilingual-MiniLM-L12-v2` | `giana/embeddings.py:23-36` |

### 3.3 Datos

| Aspecto | Tecnología / decisión | Evidencia |
| --- | --- | --- |
| Base principal | **Qdrant** (vector store) | `giana/qdrant_store.py:22-23` |
| Motor | Qdrant (versión determinada por el cliente `qdrant-client`) | `requirements.txt:3` |
| ORM | No hay ORM; inserciones vía `PointStruct` y `upsert` | `giana/qdrant_store.py:104-117` |
| Migraciones | No hay; la colección se crea "si no existe" con un esquema fijo (384 dim, Cosine) | `giana/qdrant_store.py:42-63` |
| Caché | No hay Redis ni Memcached; sólo `@lru_cache` en cliente Qdrant y modelo de embeddings | `giana/qdrant_store.py:28`, `giana/embeddings.py:28` |
| Almacenamiento de objetos | No hay S3 / GCS; los documentos viven en `data/documents/` (no versionado) | `.gitignore:28-29` |
| Índices relevantes | Índice vectorial Cosine de 384 dimensiones, sobre la colección `giana_documents` (por defecto) | `giana/qdrant_store.py:57-62`, `giana/config.py:82-86` |

### 3.4 Infraestructura

| Aspecto | Tecnología / decisión | Evidencia |
| --- | --- | --- |
| Docker | **No hay** `Dockerfile`, `docker-compose.yml`, `compose.yaml` ni `docker/` | Búsqueda en raíz: no existen |
| Reverse proxy | No hay configuración de Nginx, Caddy, Traefik ni Coolify en el repo | — |
| Orquestación | No hay manifiestos de Kubernetes, Helm, Coolify, etc. | — |
| Servicios externos | **Ollama Cloud** (`https://ollama.com/api`) y opcionalmente **Qdrant Cloud** | `giana/config.py:62-64`, `giana/ollama_client.py:30-43` |
| CDN | No | — |
| DNS | No | — |
| CI/CD | No hay `.github/`, `.gitlab-ci.yml`, `Jenkinsfile` | — |
| Despliegue | Manual: `pip install -r requirements.txt` + `streamlit run app.py` (y opcionalmente `streamlit run start_ingest.py`) | `README.md:97-132` |

### 3.5 Inteligencia artificial

| Componente | Detalle | Evidencia |
| --- | --- | --- |
| LLM | **Ollama Cloud** (default `gemma3:cloud` en código; `deepseek-v4-flash:cloud` en `.env.example`/`README`) | `giana/config.py:65`, `.env.example:7` |
| Endpoint | `POST {base}/api/chat` (compatible con `https://ollama.com` o `https://ollama.com/api`) | `giana/ollama_client.py:30-43` |
| Opciones | `temperature` (default 0.2), `num_ctx` (8192), `think` (false por defecto) | `giana/ollama_client.py:54-74`, `giana/config.py:68-76` |
| Streaming | Sí, via `stream=True` + `iter_lines` | `giana/ollama_client.py:117-159` |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (multilingüe, 384 dim) vía FastEmbed | `giana/embeddings.py:36`, `giana/config.py:89-97` |
| RAG | Sí, arquitectura clásica: retrieve → context → prompt → generate, orquestado por `StateGraph` | `giana/graph.py:121-152` |
| Vector DB | Qdrant (índice Cosine 384 dim) | `giana/qdrant_store.py:57-62` |
| Agentes / tool calling | No en la versión actual (queda como "evolución futura" en comentarios) | `giana/graph.py:253-260` |
| Speech-to-text / TTS | No | — |
| Proveedor externo | Ollama Cloud (modelo remoto) | `giana/ollama_client.py:1-12` |
| Modelos locales | Solo el modelo de embeddings (ONNX local). El LLM es remoto. | `giana/embeddings.py:11-15` |

---

## 4. Arquitectura

### 4.1 Tipo

- **Monolito Python en un solo proceso** *(inferencia)*: no hay múltiples servicios; tanto la UI como la lógica corren en el mismo proceso Streamlit.
- **Frontend/backend desacoplados conceptualmente**, pero **físicamente acoplados**: `app.py` y `start_ingest.py` son aplicaciones Streamlit que importan directamente el paquete `giana`.
- **Cliente-servidor** con Streamlit como servidor web.
- **Pipeline RAG orquestado por un grafo de estados** (LangGraph `StateGraph`).
- **Sin microservicios, sin colas, sin workers separados.**

### 4.2 Diagrama de alto nivel (representación textual)

```
                                  ┌──────────────────────────────┐
Usuario (navegador)               │  Streamlit (app.py)          │
       │                          │  - chat_input                │
       │ HTTP                     │  - st.write_stream           │
       ▼                          │  - session_state (historial) │
  ┌────────────────┐               └────────────┬─────────────────┘
  │  Frontend      │                            │ import
  │  Streamlit     │  ◀─────── misma red ────── │ giana.graph
  │  (puerto       │                            ▼
  │  8501 por      │               ┌────────────────────────────┐
  │  defecto)      │               │ giana.graph.stream_giana() │
  └────────────────┘               │     │                      │
                                   │     ▼                      │
                                   │   normalize                │
                                   │     │                      │
                                   │     ▼                      │
                                   │   fixed_answer? ──sí──> END│
                                   │     │ no                  │
                                   │     ▼                      │
                                   │   retrieve                 │
                                   │     │                      │
                                   │     ▼                      │
                                   │   generate (Ollama)        │
                                   └─────┬───────────────┬──────┘
                                         │               │
                                         ▼               ▼
                                ┌────────────────┐  ┌──────────────────────┐
                                │  Qdrant        │  │  Ollama Cloud        │
                                │  (vector store)│  │  (LLM, /api/chat)    │
                                └────────────────┘  └──────────────────────┘
                                         ▲
                                         │ upsert / search
                                         │
                                ┌──────────────────────────────┐
                                │  start_ingest.py             │
                                │  (Streamlit admin)           │
                                │   │                          │
                                │   ▼                          │
                                │ ingestion.ingest_documents() │
                                │   ├── load_documents()       │
                                │   ├── extract (pypdf / utf-8)│
                                │   ├── chunk_text()           │
                                │   ├── embed_texts (FastEmbed)│
                                │   └── upsert_documents()     │
                                └──────────────────────────────┘
```

### 4.3 Comunicación entre componentes

- **UI ↔ lógica:** en el mismo proceso Python, vía import directo del paquete `giana`. No hay API REST interna.
- **Lógica ↔ Qdrant:** cliente Python `qdrant-client` (HTTP o gRPC según configuración; el código no fuerza transporte, `QdrantClient(url=...)`).
- **Lógica ↔ Ollama Cloud:** HTTPS, `POST {base}/api/chat` con header `Authorization: Bearer {OLLAMA_API_KEY}` (`giana/ollama_client.py:46-51`).
- **Embeddings:** instanciación local del modelo ONNX en el proceso. Primera ejecución descarga el modelo (FastEmbed) y queda en caché de `@lru_cache` y en disco en el cache estándar de FastEmbed.
- **Historial de chat:** vive en `st.session_state` (memoria del proceso Streamlit, no persistente).
- **Ingesta:** se dispara desde Streamlit (`start_ingest.py`) o desde CLI (`python -m ingestion.ingest_to_qdrant`).

### 4.4 Perspectiva funcional

- El flujo de **pregunta** es lineal: `normalize → fixed_answer? → retrieve → generate`.
- El flujo de **ingesta** es lineal: `load → extract → chunk → embed → upsert`.
- No hay eventos, no hay pub/sub, no hay WebSockets.
- Hay un acoplamiento débil entre `giana` y `ingestion`: ambos comparten `giana.config`, `giana.embeddings`, `giana.qdrant_store` y los modelos/funciones reutilizables.

---

## 5. Estructura del repositorio

Estructura real encontrada:

```
rag-doll/
├── app.py                          # UI principal de chat (Streamlit)
├── start_ingest.py                 # Panel admin de ingesta (Streamlit)
├── requirements.txt                # Dependencias Python
├── .env.example                    # Plantilla de variables de entorno
├── .flake8                         # Configuración de flake8 (max-line-length = 225)
├── .gitignore                      # Exclusiones (incluye .env, data/documents/*, ximenez_vectors/)
├── README.md                       # Documentación principal
├── Instructions.txt                # Pasos operativos (espejo del README)
│
├── giana/                          # Backend / lógica del asistente
│   ├── __init__.py                 # Exporta ask_giana, build_graph, stream_giana
│   ├── config.py                   # Carga .env y expone `settings`
│   ├── prompts.py                  # SYSTEM_PROMPT, FIXED_ANSWER_GIANA, FALLBACK_ANSWER
│   ├── state.py                    # GianaState (TypedDict)
│   ├── embeddings.py               # FastEmbed (texto -> vector de 384 dim)
│   ├── qdrant_store.py             # Cliente Qdrant + CRUD + búsqueda
│   ├── retriever.py                # Orquesta embed + search + score + format
│   ├── ollama_client.py            # Cliente HTTP de Ollama (sync + streaming)
│   ├── guardrails.py               # Normalización + respuestas fijas
│   ├── formatting.py               # format_context + build_user_prompt
│   └── graph.py                    # StateGraph de LangGraph + ask_giana + stream_giana
│
├── ingestion/                      # Pipeline de carga a Qdrant
│   ├── __init__.py
│   ├── extract.py                  # .txt/.md/.pdf -> texto plano
│   ├── load_documents.py           # Lee data/documents/ recursivamente
│   ├── chunk_text.py               # División por caracteres con solapamiento
│   └── ingest_to_qdrant.py         # Orquesta extract + chunk + embed + upsert
│
├── data/
│   └── documents/
│       └── .gitkeep                # Carpeta reservada (los docs NO se versionan)
│
└── docs/
    ├── GIANA_Documentacion.pdf     # PDF de documentación (≈ 18 págs.)
    └── generar_documentacion.py    # Script que genera el PDF con reportlab
```

### 5.1 Descripción de cada carpeta relevante

- **Raíz:** contiene las dos "apps" Streamlit, configuración, dependencias y documentación de alto nivel.
- **`giana/`:** núcleo del backend. Cada módulo tiene una responsabilidad única. Es donde vive toda la inteligencia de GIANA.
- **`ingestion/`:** pipeline de carga, separado del chat. Comparte helpers de embeddings y Qdrant con `giana/`.
- **`data/documents/`:** carpeta reservada (vacía en el repo gracias a `.gitkeep`) donde el operador coloca los `.txt`/`.md`/`.pdf`. No se versiona.
- **`docs/`:** contiene el PDF de documentación del proyecto y el script que lo regenera.

### 5.2 Archivos generados automáticamente

- `__pycache__/` y `*.pyc` están correctamente ignorados (`.gitignore:2-4`).
- `docs/GIANA_Documentacion.pdf` está versionado (es entregable, no regenerable trivialmente sin `reportlab`).

---

## 6. Backend (paquete `giana` + ingesta)

> Por "backend" entendemos toda la lógica que no es UI Streamlit, aunque corra en el mismo proceso.

### 6.1 Punto de entrada

No hay un `main()` único del backend. Las dos puertas de entrada reales son:

- `app.py` (Streamlit chat) → `from giana.graph import stream_giana` (`app.py:21`).
- `start_ingest.py` (Streamlit admin) → `from ingestion.ingest_to_qdrant import ingest_documents` (`start_ingest.py:29`).

Adicionalmente, `python -m ingestion.ingest_to_qdrant` es un CLI (`ingestion/ingest_to_qdrant.py:124-156`).

### 6.2 Configuración

- `giana/config.py:29-34` calcula `PROJECT_ROOT` a partir de `__file__` y carga `.env` con `python-dotenv` (silencioso si no existe).
- Los valores se leen por `_get(*nombres, default=...)` para tolerar nombres alternativos (`QDRANT_COLLECTION_NAME` ↔ `QDRANT_COLLECTION`, `EMBEDDING_MODEL_NAME` ↔ `EMBEDDING_MODEL`, `EMBEDDING_VECTOR_SIZE` ↔ `VECTOR_SIZE`).
- `Settings.validate()` devuelve advertencias (lista de strings) en vez de lanzar excepciones, pensado para que Streamlit muestre el aviso en la UI (`giana/config.py:118-137`).
- Singleton `settings` importable globalmente (`giana/config.py:145`).

### 6.3 Estructura interna

| Módulo | Responsabilidad | Funciones / clases clave |
| --- | --- | --- |
| `giana/config.py` | Configuración | `Settings`, `settings`, `get_settings()` |
| `giana/prompts.py` | Identidad y tono | `SYSTEM_PROMPT`, `FIXED_ANSWER_GIANA`, `FALLBACK_ANSWER` |
| `giana/state.py` | Estado del grafo | `GianaState` (TypedDict, `total=False`) |
| `giana/embeddings.py` | Embeddings | `_get_model()`, `embed_text`, `embed_texts` |
| `giana/qdrant_store.py` | Capa de persistencia | `get_qdrant_client`, `ensure_collection_exists`, `_stable_id`, `upsert_documents`, `search_similar`, `count_points`, `collection_info`, `reset_collection` |
| `giana/retriever.py` | Capa de búsqueda | `retrieve_context` |
| `giana/ollama_client.py` | Cliente LLM | `_build_chat_url`, `_build_headers`, `_build_payload`, `generate_answer`, `generate_answer_stream`, `OllamaError` |
| `giana/guardrails.py` | Reglas deterministas | `normalize_question`, `answer_fixed_question` |
| `giana/formatting.py` | Formateo de contexto y prompt | `format_context`, `build_user_prompt` |
| `giana/graph.py` | Orquestación | `normalize_node`, `fixed_answer_node`, `retrieve_node`, `generate_node`, `build_graph`, `ask_giana`, `stream_giana` |
| `giana/__init__.py` | API pública del paquete | re-exporta `ask_giana`, `build_graph`, `stream_giana` |
| `ingestion/extract.py` | Lectura de archivos | `is_supported`, `extract_text_from_bytes`, `extract_text_from_path`, `SUPPORTED_EXTENSIONS` |
| `ingestion/load_documents.py` | Recorrido del filesystem | `load_documents`, `DOCUMENTS_DIR` |
| `ingestion/chunk_text.py` | Troceado por caracteres | `chunk_text` |
| `ingestion/ingest_to_qdrant.py` | Orquestación de ingesta | `build_chunks`, `ingest_documents`, `ingest_from_folder`, `main` |

### 6.4 Rutas, controladores, servicios

> No hay framework HTTP. Toda "ruta" se implementa como una función de Streamlit (`main`, `render_*`) o como un punto de entrada CLI. Listamos las entradas que pueden considerarse funcionalmente equivalentes a "endpoints" de una API:

| Tipo | Función / ruta | Qué hace | Auth |
| --- | --- | --- | --- |
| UI | `app.py:main()` (`app.py:169-231`) | Renderiza el chat y maneja la pregunta del usuario | Ninguna |
| UI | `start_ingest.py:main()` (`start_ingest.py` completo) | Renderiza el panel admin (subida, indexación, prueba) | Ninguna |
| UI | `app.py:_preload_embeddings()` (`app.py:87-98`) | Cachea el modelo de embeddings en `st.cache_resource` | — |
| UI | `app.py:render_sidebar()` (`app.py:104-134`) | Muestra info, "qué puedo hacer", advertencias de `.env` | — |
| UI | `start_ingest.py:render_collection_status()` (`start_ingest.py:132-161`) | Llama a `collection_info()` y muestra métricas | — |
| UI | `start_ingest.py:documents_from_uploads()` (`start_ingest.py:172-201`) | Convierte uploads en `documents` | — |
| Backend | `giana.graph.stream_giana(question, holder)` (`giana/graph.py:193-250`) | **Endpoint funcional de pregunta**: produce la respuesta en streaming | — |
| Backend | `giana.graph.ask_giana(question)` (`giana/graph.py:159-190`) | **Endpoint funcional de pregunta sincrónico** | — |
| Backend | `giana.graph.build_graph()` (`giana/graph.py:121-152`) | Construye y compila el `StateGraph` | — |
| Backend | `giana.retriever.retrieve_context(question, top_k)` (`giana/retriever.py:20-63`) | **Endpoint funcional de búsqueda** | — |
| Backend | `giana.qdrant_store.search_similar(vector, top_k)` (`giana/qdrant_store.py:121-153`) | Búsqueda vectorial cruda | — |
| Backend | `giana.qdrant_store.upsert_documents(chunks)` (`giana/qdrant_store.py:80-118`) | Inserción / actualización | — |
| Backend | `giana.qdrant_store.reset_collection()` (`giana/qdrant_store.py:201-214`) | Borrado destructivo (con confirmación en UI) | — |
| Backend | `giana.qdrant_store.collection_info()` (`giana/qdrant_store.py:174-198`) | Estado de la colección | — |
| Backend | `giana.ollama_client.generate_answer(system, user)` (`giana/ollama_client.py:77-114`) | Llamada sincrónica a Ollama | — |
| Backend | `giana.ollama_client.generate_answer_stream(system, user)` (`giana/ollama_client.py:117-159`) | Generador para streaming | — |
| CLI | `python -m ingestion.ingest_to_qdrant` (`ingestion/ingest_to_qdrant.py:124-156`) | Ingesta por consola | — |

> **No hay autenticación en ninguna de estas entradas.**

### 6.5 Middlewares / manejo de errores / logging

- No hay middlewares (no hay framework HTTP).
- **Manejo de errores:** muy defensivo. Se usa `try/except Exception` con `noqa: BLE001` en:
  - `app.py:217-219` (UI: blindaje de la respuesta).
  - `giana/graph.py:66-71` (recuperación de contexto).
  - `giana/graph.py:88-96` (generación).
  - `giana/graph.py:174-183` (top-level del grafo).
  - `giana/graph.py:227-234` (modo streaming).
  - `giana/ollama_client.py:88-100` (HTTP).
  - `giana/qdrant_store.py:165-171` (count).
  - `giana/qdrant_store.py:189-196` (collection_info).
  - `start_ingest.py:198-199, 270-271, 314-315, 337-338, 355-357` (UI ingesta).
- **Logging:** no se usa el módulo `logging` de Python. El progreso se reporta por *callbacks* (`ProgressCallback = Callable[[str, float], None]`, `ingestion/ingest_to_qdrant.py:30`) o `print` en CLI (`ingestion/ingest_to_qdrant.py:127-152`). La UI muestra `st.warning`, `st.error`, `st.info`, `st.success`.

### 6.6 Acceso a datos

- Toda la persistencia pasa por `giana.qdrant_store` (Qdrant). No hay SQL.
- Los IDs de los puntos se derivan de un hash SHA-256 sobre `source + chunk_index + primeros 64 chars` (`giana/qdrant_store.py:66-77`), lo que hace la reindexación idempotente a nivel de chunk.

### 6.7 Migraciones

- No hay sistema de migraciones. La única "migración" implícita es la creación de la colección con `size=384, distance=Cosine` la primera vez (`giana/qdrant_store.py:42-63`).
- **Implicancia:** cambiar el modelo de embeddings o la dimensionalidad exige borrar la colección manualmente (UI lo permite en `start_ingest.py:319-338`).

### 6.8 Servicios externos

- **Ollama Cloud** (`https://ollama.com/api` por defecto). El código tolera tanto `https://ollama.com` como `https://ollama.com/api` (`giana/ollama_client.py:30-43`).
- **Qdrant** (local por defecto en `http://localhost:6333`; configurable a Qdrant Cloud con API key).
- **FastEmbed** descarga el modelo de embeddings en la primera ejecución (cachea localmente, gestionado por la propia librería).

---

## 7. Frontend (interfaces Streamlit)

### 7.1 Arquitectura de componentes

Dos apps Streamlit independientes. No hay routing multipágina dentro de la misma app (no se usa `pages/`). Cada app es autocontenida:

- `app.py` (chat del visitante) — un solo archivo, funciones `inject_styles`, `render_sidebar`, `init_history`, `render_sources`, `render_history`, `main`.
- `start_ingest.py` (panel admin) — un solo archivo con 4 pestañas (`st.tabs`): Subir, Carpeta local, Administrar, Probar búsqueda.

### 7.2 Páginas y navegación

- **Chat (`app.py`):** un único "layout wide" con sidebar informativa y un `st.chat_input` central. Sin navegación interna.
- **Admin (`start_ingest.py`):** navegación por pestañas (`tab_subir`, `tab_carpeta`, `tab_admin`, `tab_probar`).

### 7.3 Estado y comunicación con la API

- **Estado de UI:** `st.session_state.messages` (lista de `{role, content, docs}`) — `app.py:140-163`. No se persiste entre reinicios.
- **Comunicación con el backend:** se hace **directamente** importando `giana.graph.stream_giana`. No hay fetch HTTP, no hay cliente API, no hay serialización JSON. La "API" es una función Python.
- **Cache de modelo:** `@st.cache_resource` para precargar embeddings (`app.py:87-98`).
- **Caché de consultas:** no hay. Cada pregunta re-calcula embeddings y re-consulta Qdrant.

### 7.4 Autenticación y sesiones

- **No hay autenticación.**
- **No hay sesiones persistentes** más allá de `st.session_state` (memoria del proceso).
- **No hay cookies de aplicación, JWT ni OAuth** (todo esto se analiza en §9).

### 7.5 Componentes reutilizables

- `app.py` y `start_ingest.py` son **independientes**; no comparten un módulo `ui/`. Hay duplicación menor de estilos y patrones (botones, cards) entre los dos archivos, pero no es significativa.

### 7.6 Formularios

- `st.file_uploader` (múltiple, con `accept_multiple_files=True`).
- `st.slider` (tamaño de chunk y solapamiento, top_k).
- `st.text_input` (consulta de prueba).
- `st.checkbox` (confirmación de borrado).
- `st.button` (indexar, vaciar).
- `st.chat_input` (pregunta del usuario).

### 7.7 Diseño responsive

- Streamlit maneja el layout responsive automáticamente. La app usa `layout="wide"` (`app.py:29`).
- No hay breakpoints personalizados; el CSS inyectado define variables y un hero con gradiente, pero no media queries (`app.py:36-81`).

### 7.8 Librerías visuales

- Solo Streamlit. No hay Tailwind, Bootstrap, MUI, Ant Design, etc.

### 7.9 Manejo de errores en la UI

- `app.py:217-220` atrapa cualquier excepción en el stream y muestra un mensaje genérico más el detalle técnico en `st.caption`.
- `start_ingest.py` tiene `try/except` con `st.error` en subida, indexación, vaciado y prueba de búsqueda.

### 7.10 Loading states

- `st.progress(frac, text=msg)` para ingesta (`start_ingest.py:251-254, 296-299`).
- `st.spinner("Buscando...")` para la pestaña de prueba (`start_ingest.py:352`).
- `st.balloons()` al finalizar ingesta (`start_ingest.py:269, 313`).
- El stream de la respuesta produce una sensación de carga progresiva sin spinner explícito.

### 7.11 Recorrido típico del usuario

**Visitante (chat):**
1. Abre la URL de la app.
2. Ve un hero con título, descripción y "chips" temáticos.
3. Lee la barra lateral (qué es GIANA, qué puede hacer, cómo funciona).
4. Escribe su primera pregunta en el `st.chat_input`.
5. Ve su mensaje aparecer en un `st.chat_message("user")`.
6. Ve la respuesta escribiéndose en vivo en un `st.chat_message("assistant")`.
7. Despliega el "📄 Fuentes utilizadas" para ver de qué documentos salió la información.
8. Continúa la conversación; el historial se mantiene hasta que refresca o cierra.

**Administrador (carga de conocimiento):**
1. Abre la URL de `start_ingest.py`.
2. Ve el estado de la colección (existe/no existe, puntos, dimensiones).
3. Ajusta chunk_size y overlap en la barra lateral.
4. Sube archivos o indexa la carpeta `data/documents/`.
5. Opcionalmente vacía la colección (con confirmación).
6. Opcionalmente prueba una búsqueda semántica con `top_k` ajustable.

---

## 8. Modelo de datos

> El proyecto **no usa una base de datos relacional**. El único datastore persistente es Qdrant. El "modelo" se modela como puntos con payload.

### 8.1 Entidades

#### `Point` (punto de Qdrant, colección `giana_documents` por defecto)

| Campo | Tipo | Descripción |
| --- | --- | --- |
| `id` | UUID (str) | SHA-256 de `source + chunk_index + primeros 64 chars del texto` (`giana/qdrant_store.py:66-77`) |
| `vector` | `list[float]` (384) | Embedding del chunk (Cosine distance) |
| `payload.text` | `str` | Texto del chunk |
| `payload.source` | `str` | Nombre del archivo original |
| `payload.chunk_index` | `int` | Posición del chunk dentro del documento |
| `payload.metadata` | `dict` | Metadatos arbitrarios (ej.: `{"path": "data/documents/archivo.md", "origin": "upload"}`) |

Definido en `giana/qdrant_store.py:80-118` (upsert) y `giana/qdrant_store.py:121-153` (search).

#### `GianaState` (estado efímero del grafo, en memoria)

Definido en `giana/state.py:21-48`:

| Campo | Tipo | Descripción |
| --- | --- | --- |
| `question` | `str` | Pregunta original del usuario |
| `normalized_question` | `str` | Pregunta normalizada (lowercase, sin tildes, sin signos) |
| `retrieved_docs` | `list` | Documentos recuperados de Qdrant |
| `context` | `str` | Contexto formateado para el prompt |
| `answer` | `str` | Respuesta final |
| `route` | `str` | `"fixed"` o `"rag"` |
| `error` | `Optional[str]` | Mensaje de error si ocurrió |

#### Mensaje de chat (en `st.session_state.messages`)

Definido implícitamente en `app.py:143, 210, 230`:

| Campo | Tipo | Descripción |
| --- | --- | --- |
| `role` | `"user" \| "assistant"` | Quién escribió el mensaje |
| `content` | `str` | Texto |
| `docs` | `list` (opcional) | Fuentes utilizadas en la respuesta |

### 8.2 Relaciones

No hay SQL, no hay FKs, no hay joins. **No se modelan entidades de "usuario"** (no hay autenticación). El esquema es plano: cada chunk es un punto independiente en una única colección. La única "relación" lógica es:

```
Documento (archivo .txt/.md/.pdf en data/documents/)
   └── 1..N → Chunks (puntos de Qdrant)
                  ├── vector (384 dim)
                  ├── source (nombre del archivo)
                  ├── chunk_index (entero)
                  └── metadata (libre: {path, origin})
```

> No se inventa ninguna otra relación; el código no soporta usuarios, sesiones, feedback, versiones de documentos ni multi-tenant.

### 8.3 Índices y esquema del vector store

- `vectors_config = VectorParams(size=384, distance=Distance.COSINE)` (`giana/qdrant_store.py:57-62`).
- No se configuran índices secundarios (payload indexes) ni filtros nombrados. La búsqueda es solo por similitud del vector, sin filtros por `source` o `chunk_index` en el flujo actual.

---

## 9. Autenticación y seguridad

### 9.1 Estado de la autenticación

**No existe autenticación de usuarios en la aplicación.** Ni `app.py` ni `start_ingest.py` piden credenciales, no hay JWT, no hay OAuth, no hay 2FA, no hay roles, no hay permisos. Cualquier persona con acceso de red al puerto de Streamlit (8501 por defecto) puede:

- Chatear con GIANA y consumir la API de Ollama (con costo).
- Subir documentos, indexar y vaciar la colección.

### 9.2 Manejo de secretos

- `OLLAMA_API_KEY` y `QDRANT_API_KEY` se leen desde `.env` (`giana/config.py:61-80`).
- `.env` está en `.gitignore` (línea 23).
- `Settings.validate()` no imprime el valor, solo avisa si falta (`giana/config.py:118-137`).
- La UI muestra advertencias genéricas con `st.warning("Revisá tu archivo .env:\n\n- " + ...)` (`app.py:132-134`, `start_ingest.py:123-126`).
- En caso de error HTTP de Ollama, el código trunca la respuesta a 300 caracteres (`giana/ollama_client.py:97-100, 138-140`) — buena práctica para no filtrar tokens en headers reflejados.
- `docs/generar_documentacion.py:562` muestra una clave ficticia `"tu-clave-secreta"` en el ejemplo de `.env` (es un placeholder, no un secreto real).

> No se observan secretos reales en el repositorio.

### 9.3 CSRF / CORS / cookies

- **CSRF:** no aplica (no hay formularios web HTML, todo es Streamlit).
- **CORS:** no se configura. Streamlit no lo expone como API REST.
- **Cookies:** Streamlit maneja cookies internas de sesión, pero la app no usa cookies de aplicación.

### 9.4 Validación de entradas

- `is_supported(filename)` valida extensiones de archivo (`ingestion/extract.py:28-30`).
- `extract_text_from_bytes` lanza `ValueError` para formatos no soportados (`ingestion/extract.py:65-73`).
- `ingestion/load_documents.py:55-59` traga silenciosamente `UnicodeDecodeError, OSError, ValueError` para no romper la ingesta por un archivo malformado.
- `embed_text` tolera texto vacío o `None` devolviendo un vector de ceros (`giana/embeddings.py:48-50`).
- `chunk_text` corrige `overlap >= chunk_size` automáticamente (`ingestion/chunk_text.py:42-44`).
- `retrieve_context` ignora preguntas vacías (`giana/retriever.py:36-38`).
- **No hay validación de tamaño de archivo en `start_ingest.py`** (un usuario podría subir un PDF muy grande y agotar memoria del proceso). *(Hallazgo §18.)*

### 9.5 Rate limiting

- **No hay.** Cada request a la UI dispara una llamada a Ollama sin throttling.

### 9.6 Almacenamiento de contraseñas / hashes

- No aplica (no hay usuarios).

### 9.7 Exposición de endpoints

- Streamlit por defecto escucha en `0.0.0.0:8501`. No hay configuración de red en el repo.
- `app.py` y `start_ingest.py` son URLs públicas si se exponen sin proxy. *(Riesgo §18.)*

### 9.8 Subida de archivos

- `start_ingest.py:226-231` usa `st.file_uploader(..., type=[...], accept_multiple_files=True)`. El contenido se lee con `archivo.getvalue()` (`start_ingest.py:186`).
- Se procesan PDFs con `pypdf` (`ingestion/extract.py:41-53`). `pypdf` historically ha tenido CVEs; **recomienda** mantenerlo actualizado. *(Hallazgo §18.)*
- No hay validación de tipo MIME real (se confía en la extensión).

### 9.9 Manejo de secretos en el repo

- `giana/ollama_client.py:46-51`: el header `Authorization: Bearer {OLLAMA_API_KEY}` se construye solo si la clave está presente. Nunca se loguea el header.

### 9.10 Clasificación de hallazgos de seguridad

| # | Hallazgo | Severidad | Área | Evidencia |
| --- | --- | --- | --- | --- |
| S-1 | No hay autenticación ni control de acceso en ninguna de las dos apps | **ALTO** | Streamlit (app + admin) | `app.py`, `start_ingest.py` |
| S-2 | No hay rate limiting; cualquier request consume API paga de Ollama | **ALTO** | `giana/ollama_client.py` | `giana/ollama_client.py:117-159` |
| S-3 | `start_ingest.py` no limita tamaño de archivo subido (riesgo DoS por memoria/CPU) | **MEDIO** | Ingesta | `start_ingest.py:226-231`, `ingestion/extract.py` |
| S-4 | Dependencia de `pypdf` (historial de CVEs en parsers PDF) — se recomienda `pinned version` y renovación periódica | **MEDIO** | Ingesta | `requirements.txt:9`, `ingestion/extract.py:41-53` |
| S-5 | No hay validación de MIME; se confía en la extensión del archivo | **BAJO** | Ingesta | `ingestion/extract.py:65-73` |
| S-6 | El panel admin (`start_ingest.py`) permite vaciar la colección con un solo checkbox + botón | **MEDIO** (operativo) | Admin | `start_ingest.py:319-338` |
| S-7 | El modelo de embeddings y el modelo de LLM son remotos; el prompt y el contexto se envían a Ollama Cloud (consideraciones de privacidad si se cargan documentos sensibles) | **MEDIO** | Datos | `giana/ollama_client.py:54-74` |
| S-8 | No hay HTTPS configurado en la app (depende del despliegue) | **INFORMATIVO** | Despliegue | — (no hay config) |
| S-9 | `.env.example` contiene valores no sensibles pero específicos del modelo (`deepseek-v4-flash:cloud`); cualquier rotación exige edit manual | **INFORMATIVO** | Configuración | `.env.example:7` |
| S-10 | Mensaje de error HTTP de Ollama se trunca a 300 chars (buena práctica para no filtrar tokens) — **positivo** | **INFORMATIVO** | Cliente | `giana/ollama_client.py:97-100, 138-140` |

---

## 10. Flujos principales

### 10.1 Flujo: el visitante hace una pregunta

1. El usuario escribe en `st.chat_input` (`app.py:204`).
2. `app.py:208-210` muestra el mensaje del usuario y lo guarda en `st.session_state.messages`.
3. `app.py:216` invoca `st.write_stream(stream_giana(pregunta, holder))`.
4. `stream_giana` (`giana/graph.py:193-250`):
   1. Normaliza la pregunta (`guardrails.normalize_question`).
   2. Si es una pregunta de identidad (set en `guardrails.py:57-69`), emite la respuesta fija y termina.
   3. Si no, llama a `retrieve_context(pregunta)` (`giana/retriever.py`).
5. `retrieve_context`:
   1. Convierte la pregunta en vector (`embed_text`).
   2. Busca los `top_k` (default 8) más parecidos en Qdrant (`search_similar`).
   3. Filtra por `SCORE_THRESHOLD` (default 0.30) (`giana/retriever.py:52-54`).
   4. Si todos quedan fuera, devuelve lista vacía. (Nota: si los resultados están bajo umbral, **se descartan todos**, sin devolver el mejor como respaldo — ver §18.)
   5. Si hay relevantes, formatea el contexto (`format_context`) respetando `MAX_CONTEXT_CHARS`.
6. `stream_giana` construye el prompt de usuario (`build_user_prompt`) con o sin contexto.
7. Llama a `generate_answer_stream(SYSTEM_PROMPT, user_prompt)` y emite cada chunk al vuelo.
8. Si Ollama falla (`OllamaError`), emite un mensaje de fallback y guarda el error en `holder["error"]` (`giana/graph.py:245-250`).
9. `app.py:222-226` muestra el `expander` con las fuentes y, si hubo error, un caption con el detalle técnico.
10. `app.py:229-231` persiste la respuesta y los documentos en `st.session_state.messages`.

### 10.2 Flujo: el administrador indexa documentos por UI

1. Operador abre `streamlit run start_ingest.py`.
2. Ajusta `chunk_size` y `overlap` en la barra lateral (`start_ingest.py:111-115`).
3. Elige pestaña "Subir archivos" o "Carpeta local".
4. Sube archivos o usa los de `data/documents/`.
5. La UI cuenta chunks estimados (`count_chunks`, `start_ingest.py:204-209`).
6. Pulsa "🚀 Indexar". La barra de progreso se actualiza vía callback `on_progress`.
7. `ingest_documents` (`ingestion/ingest_to_qdrant.py:61-109`):
   1. Llama a `build_chunks` (chunking).
   2. Llama a `embed_texts` (FastEmbed en lote).
   3. `ensure_collection_exists()`.
   4. `upsert_documents(chunks)` (Qdrant).
8. Muestra métrica final con documentos / chunks / puntos.
9. `st.balloons()` como celebración.

### 10.3 Flujo: el administrador vacía la colección

1. Operador va a pestaña "Administrar" (`start_ingest.py:319-338`).
2. Marca el checkbox de confirmación.
3. Pulsa "🗑️ Vaciar colección".
4. Se invoca `reset_collection()` (`giana/qdrant_store.py:201-214`): `delete_collection` + `ensure_collection_exists`.
5. La colección queda vacía y lista para reindexar.

### 10.4 Flujo: el administrador prueba una búsqueda

1. Pestaña "Probar búsqueda" (`start_ingest.py:341-368`).
2. Escribe una consulta y un `top_k`.
3. `retrieve_context(consulta, top_k)` ejecuta la búsqueda semántica.
4. La UI muestra cada resultado con fuente, score y preview del texto.

### 10.5 Flujo: el operador genera el PDF de documentación

1. Activa el venv.
2. Ejecuta `docs/generar_documentacion.py`.
3. El script usa `reportlab` para componer el PDF (portada, índice, 11 secciones).
4. Genera `docs/GIANA_Documentacion.pdf`.

---

## 11. Dependencias

Listado tal cual en `requirements.txt`:

| Paquete | Versión | Uso en el código | Observación |
| --- | --- | --- | --- |
| `streamlit` | (sin pin) | `app.py`, `start_ingest.py` | Esencial |
| `python-dotenv` | (sin pin) | `giana/config.py:21` | Esencial |
| `qdrant-client` | (sin pin) | `giana/qdrant_store.py:22-23` | Esencial |
| `fastembed` | (sin pin) | `giana/embeddings.py:23` | Esencial |
| `langgraph` | (sin pin) | `giana/graph.py:26` | Esencial |
| `requests` | (sin pin) | `giana/ollama_client.py:18` | Esencial |
| `pydantic` | (sin pin) | **No se usa directamente** | Probable dependencia transitiva de `langgraph`; podría removerse de `requirements.txt` si se confirma |
| `typing-extensions` | (sin pin) | No se importa explícitamente | Dependencia transitiva habitual |
| `pypdf` | (sin pin) | `ingestion/extract.py:41` | Esencial para PDFs |
| `reportlab` | (sin pin) | `docs/generar_documentacion.py:25-42` | Solo se usa para generar el PDF de documentación, no en runtime del chat |

### Observaciones

- **Ninguna dependencia está pineada.** Se recomienda fijar versiones (`streamlit==1.x.y`, etc.) para reproducibilidad.
- `pydantic` y `typing-extensions` aparecen en `requirements.txt` pero no se importan explícitamente; podrían ser redundantes o intencionales para que `langgraph` no falle. *(Hallazgo §17.)*
- No hay separación entre dependencias de runtime, de desarrollo y de documentación. `reportlab` se mezcla con dependencias críticas. *(Hallazgo §17.)*
- No hay gestor de entorno (Pipenv, Poetry, uv, `pyproject.toml`). Solo `requirements.txt` y `.flake8`.

---

## 12. Calidad del código

### 12.1 Puntos fuertes

- **Organización excelente.** Cada archivo tiene una única responsabilidad claramente delimitada; los nombres son muy descriptivos.
- **Separación de responsabilidades.** UI (`app.py`, `start_ingest.py`) no contiene lógica de embeddings, Qdrant ni Ollama; toda la inteligencia está en `giana/`.
- **Coherencia.** Todos los módulos usan `from __future__ import annotations`, type hints modernos y docstrings largas en español muy didácticas.
- **Modularidad.** El grafo LangGraph está correctamente modelado como nodos pequeños y testeables de forma aislada.
- **Cohesión alta, acoplamiento bajo.** `giana.retriever` solo conoce `embeddings`, `qdrant_store` y `formatting`; `giana.ollama_client` no sabe nada del RAG.
- **Manejo de errores uniforme y defensivo.** Es discutible si capturar `Exception` en todos lados es ideal, pero al menos es consistente y pensado para que la UI nunca se rompa.
- **Nomenclatura clara.** Funciones en `snake_case`, clases en `PascalCase`, mensajes al usuario en español rioplatense coherente con la marca.
- **Documentación interna muy buena.** Docstrings extensas, con analogías "para niños" (sobre todo en `docs/generar_documentacion.py`).
- **Sin código muerto evidente.** Cada función parece usada en alguna parte.

### 12.2 Aspectos mejorables

- **Sin tests automatizados** (ver §16).
- **Sin tipado estricto** (no hay `mypy.ini`, `py.typed`, ni enforcement en CI).
- **Uso extensivo de `try/except Exception`** con `noqa: BLE001`: pragmático pero reduce la observabilidad de fallos.
- **Duplicación menor de patrones UI** entre `app.py` y `start_ingest.py` (estilos, `holder` con claves repetidas, callbacks de progreso). No es crítico.
- **Sin uso del módulo `logging`**: el "logging" se hace con `print` y callbacks, lo que dificulta la trazabilidad en producción.
- **Magic strings** para el `route` (`"fixed"`, `"rag"`) en `giana/state.py:44` y `giana/graph.py:57, 58`. Podría ser un Enum.
- **Acoplamiento del prompt a la temática** del geoparque en `giana/prompts.py:31-88` (es por diseño, pero merece estar aislado — ya lo está, en `prompts.py`).
- **Comentarios en español extensos**: positivos para didáctica, pero si se quisiera abrir el proyecto a contributors angloparlantes, sería un esfuerzo de internacionalización.

### 12.3 Complejidad

- La complejidad ciclomática por función es muy baja. La función más larga es `add_brain` en `docs/generar_documentacion.py:515-764` (que es solo del PDF), y dentro de `giana/` la más larga es `stream_giana` (≈ 60 líneas) con un solo nivel de anidación.
- No hay algoritmos complejos; las operaciones dominantes son llamadas a librerías externas.

---

## 13. Performance

### 13.1 Backend

- **Caché de cliente Qdrant y de modelo de embeddings** mediante `@lru_cache(maxsize=1)` (`giana/qdrant_store.py:28`, `giana/embeddings.py:28`). Esto evita reconexiones y recargas de modelo.
- **Caché en UI** con `@st.cache_resource` (`app.py:87-98`) para precalentar el modelo de embeddings en el proceso de Streamlit.
- **Embeddings en lote** en ingesta (`embed_texts`, `giana/embeddings.py:58-71`). Buena práctica.
- **`format_context` corta el contexto** si supera `MAX_CONTEXT_CHARS` (default 24000) para no desbordar la ventana del modelo (`giana/formatting.py:38-50`). Bien.
- **`SCORE_THRESHOLD` (default 0.30)** reduce el número de fragmentos enviados al modelo, mejorando latencia y reduciendo ruido.
- **Streaming** de la respuesta al modelo (`giana/ollama_client.py:117-159`) → latencia percibida muy baja.

### 13.2 Posibles mejoras (sin implementar)

- **Reindexación incremental**: el código reembebe y re-sube todo el contenido en cada ingesta completa. Si los documentos crecen, esto se vuelve O(n) en embeddings por corrida. No hay detección de cambios.
- **Sin paralelismo explícito** en la ingesta: `embed_texts` usa internamente FastEmbed, que sí paraleliza, pero la subida a Qdrant se hace con un único `client.upsert(...)` (`giana/qdrant_store.py:117`). Para datasets grandes podría hacerse en batches paralelos.
- **Sin caché de búsqueda**: cada pregunta vuelve a hacer `embed_text` + `query_points` desde cero. Para preguntas repetidas, podría memorizarse el último resultado.
- **`search_similar` no proyecta ni filtra por `source`**: si el corpus es heterogéneo, podría ser útil permitir filtros.
- **Sin paginación de resultados**: `top_k` máximo 10 en la UI de prueba (`start_ingest.py:349`); no es problema en sí.
- **Sin compresión de payloads**: el texto se guarda completo en `payload.text` y se devuelve completo. Para documentos muy grandes, podría ser un peso a la hora de transferir desde Qdrant.

### 13.3 Frontend

- Sin React/Virtual DOM, todo se rerenderiza en cada interacción (naturaleza de Streamlit). Esto es aceptable para la escala actual.
- `st.balloons()` y `st.progress` son razonables; `st.balloons` no debe usarse en producción pesada.
- Sin code splitting ni lazy loading (no aplica en Python).

---

## 14. Escalabilidad

### 14.1 Usuarios concurrentes

- Streamlit escala razonablemente para algunos usuarios concurrentes, pero **un solo proceso** maneja toda la conversación + embeddings + Qdrant + Ollama. Con 10+ usuarios simultáneos, el modelo de embeddings local empieza a ser un cuello de botella (compartido, sin re-entradas problemáticas porque FastEmbed soporta batch).
- No hay balanceo, no hay workers de Streamlit, no hay `streamlit --server.enableXsrfProtection` ni tuning de `--server.maxUploadSize`.

### 14.2 Cantidad de registros

- **Qdrant escala muy bien** para millones de puntos con índice Cosine; el proyecto está bien dimensionado para crecer.
- El chunking es ingenuo (por caracteres, sin respetar párrafos ni oraciones). Para corpus muy grandes podría perder contexto significativo. *(Hallazgo §17.)*
- No hay paginación, deduplicación, ni versionado de documentos.

### 14.3 Almacenamiento

- `data/documents/` no versionado → sin backup automático (depende del operador).
- No hay replicación, snapshots, ni cuotas.

### 14.4 Caché

- Solo `@lru_cache` local. No hay Redis. Para alta concurrencia, los embeddings se recalculan en cada proceso; en multi-instancia cada uno tendría su copia del modelo en memoria.

### 14.5 Sesiones

- `st.session_state` no escala horizontalmente. Si se ejecutan múltiples réplicas de Streamlit, las sesiones se rompen (a menos que se configure un session store externo, lo cual no está hecho).

### 14.6 Base de datos

- Qdrant local o cloud. Con Cloud, escala horizontalmente. El código no hace nada que impida el escalado.

### 14.7 Servicios externos

- **Ollama Cloud** es un punto único de fallo. Latencia de Ollama es variable; con `num_ctx=8192` y `stream=true` se mitiga, pero no hay circuit breaker, no hay fallback a otro proveedor.

### 14.8 Procesos CPU-intensive

- El modelo de embeddings (ONNX) consume CPU al embedding inicial y en cada batch. Es CPU-bound.
- El grafo LangGraph es muy ligero.

### 14.9 Memoria

- El modelo de embeddings (~50–100 MB según el modelo exacto) se carga una vez por proceso. En instancias con poca RAM, podría ser un problema.
- Los uploads de PDF se leen completos en memoria (`archivo.getvalue()`). PDFs muy grandes podrían agotar RAM. *(Hallazgo §18.)*

### 14.10 Horizontal scaling

- **No está preparado**. Un deploy multi-instancia requeriría:
  - Almacenar el historial en algo externo (Redis, DB).
  - Compartir el modelo de embeddings (en disco, lo cual ya ocurre) y aceptar el costo de warm-up por instancia.
  - Configurar Qdrant remoto o clusterizado.
  - Balanceador con sticky sessions si se quiere mantener `st.session_state`.

### 14.11 Cuellos de botella previsibles

1. Latencia de Ollama Cloud (variable, hasta 120 s configurado en `giana/ollama_client.py:23`).
2. Memoria del proceso de Streamlit con muchos PDFs en `data/documents/`.
3. Latencia de la primera pregunta por la descarga del modelo de embeddings.
4. Saturación del contexto (8k tokens) si la suma de fragmentos + system prompt excede la ventana.

---

## 15. Observabilidad

### 15.1 Lo que existe

- **Reportes de progreso en ingesta** vía callback (`start_ingest.py:251-254, 296-299`).
- **Mensajes en consola** en modo CLI (`ingestion/ingest_to_qdrant.py:127-152`).
- **Advertencias de configuración** amigables en la UI (`app.py:132-134`, `start_ingest.py:123-126`).
- **Mensajes de error en la UI** con `st.error` y `st.caption` (`app.py:218-226`, `start_ingest.py:271, 315, 338, 357`).
- **Spinners y barras de progreso** en la UI.
- **Holder dict en streaming** que transporta `retrieved_docs`, `context` y `error` desde el backend hasta la UI (`giana/graph.py:211-215`).

### 15.2 Lo que no existe

- **No hay `logging`** (no se importa el módulo estándar `logging` en ningún archivo del proyecto).
- **No hay health check** HTTP (no hay un endpoint `/health`).
- **No hay métricas** (Prometheus, OpenTelemetry, StatsD, etc.).
- **No hay tracing distribuido**.
- **No hay auditoría** de quién preguntó qué (no hay usuarios).
- **No hay tracking de excepciones** (Sentry, Rollbar, etc.).
- **No hay logs persistentes**.

### 15.3 Recomendación conceptual

- Introducir `logging` configurado por entorno (JSON en producción, texto en dev).
- Añadir un endpoint `/healthz` (puede ser un Streamlit `st.write("OK")` detrás de un path, o un mini-FastAPI paralelo).
- Capturar excepciones con un handler global que las reporte a un sink externo.

---

## 16. Testing

### 16.1 Estado actual

- **No existen tests automatizados** en el repositorio. No hay carpetas `tests/`, `test/`, ni archivos `test_*.py`.
- No hay `pytest.ini`, `tox.ini`, ni configuración de CI.
- No hay `Makefile`, `noxfile.py` ni scripts de testing.

### 16.2 Partes sin cobertura

Prácticamente todas:

- `giana/embeddings.py` (modelo, batch, edge cases de texto vacío).
- `giana/qdrant_store.py` (create, upsert, search, count, reset, idempotencia del ID estable).
- `giana/retriever.py` (filtro de score, contexto vacío, error en Qdrant).
- `giana/ollama_client.py` (timeouts, errores HTTP, formato de respuesta inesperado, streaming).
- `giana/guardrails.py` (normalización unicode, tildes, mayúsculas, frases compuestas).
- `giana/formatting.py` (límite de caracteres, contexto vacío, etiquetas).
- `giana/graph.py` (rutas, errores en cada nodo, `ask_giana` vs `stream_giana`).
- `ingestion/extract.py` (PDFs vacíos, con encoding inválido, con texto escaneado).
- `ingestion/chunk_text.py` (overlap >= chunk_size, texto vacío, overlap 0).
- `ingestion/ingest_to_qdrant.py` (cancelación, progreso, partial failure).
- `app.py` y `start_ingest.py` (smoke tests, mocked backends).

### 16.3 Riesgo

- Cualquier refactor de la lógica del grafo o del prompt es de **alto riesgo**: no hay red de seguridad.

---

## 17. Deuda técnica detectada

| # | Descripción | Impacto | Prioridad | Área | Recomendación conceptual |
| --- | --- | --- | --- | --- | --- |
| TD-01 | Ausencia total de tests automatizados | Alto riesgo de regresión | **ALTO** | Todo el proyecto | Introducir `pytest` con fixtures para Qdrant y mocks para Ollama. Empezar por `guardrails`, `formatting`, `chunk_text`, `retriever` y `graph`. |
| TD-02 | `requirements.txt` sin versiones pinneadas | Builds no reproducibles | **ALTO** | Dependencias | Adoptar `pip-tools` / `uv` / `poetry` y fijar versiones; actualizar periódicamente. |
| TD-03 | `pydantic` en `requirements.txt` pero no usado explícitamente | Dependencia posiblemente redundante | **BAJO** | Dependencias | Verificar si es transitiva; remover si no se usa. |
| TD-04 | `typing-extensions` en `requirements.txt` sin import explícito | Probable transitiva | **BAJO** | Dependencias | Verificar y remover si no se usa. |
| TD-05 | Sin separación `runtime` vs `dev` vs `docs` (reportlab está en el mismo archivo) | Confusión al instalar | **MEDIO** | Dependencias | Usar `requirements-dev.txt` y mover `reportlab` a `requirements-docs.txt`. |
| TD-06 | `start_ingest.py` no limita tamaño de archivo subido | DoS por memoria/CPU | **MEDIO** | UI / Ingesta | Validar `archivo.size` antes de procesar; mostrar warning si supera umbral. |
| TD-07 | Panel admin (`start_ingest.py`) sin autenticación | Cualquiera puede borrar/ingerir | **ALTO** | Seguridad | Requerir autenticación básica o restringir por red. |
| TD-08 | `reset_collection` se ejecuta con un solo checkbox + botón (sin token, sin doble confirmación) | Borrado accidental | **MEDIO** | UI | Añadir confirmación tipeada o usar `st.dialog`. |
| TD-09 | `format_context` corta por caracteres sin contar tokens | Posible overflow de `num_ctx` | **BAJO** | RAG | Considerar un tokenizador real para medir presupuesto. |
| TD-10 | Chunking por caracteres sin respetar párrafos ni oraciones | Pérdida de coherencia semántica | **MEDIO** | Ingesta | Migrar a un splitter que respete separadores (e.g., `RecursiveCharacterTextSplitter` o `langchain.text_splitter`). |
| TD-11 | `retriever.retrieve_context` descarta **todos** los documentos si ninguno supera el umbral | Respuestas "vacías" cuando hay match parcial | **MEDIO** | RAG | Si hay resultados y todos están bajo umbral, devolver el mejor (como hacía un comentario antiguo: "conservamos el mejor"). |
| TD-12 | No hay logging estructurado | Difícil de operar en producción | **MEDIO** | Observabilidad | Adoptar `logging` con handler JSON en producción. |
| TD-13 | No hay health check ni métricas | Ceguera operativa | **MEDIO** | Observabilidad | Añadir un endpoint mínimo + export a Prometheus (futuro). |
| TD-14 | `app.py:217` y otros `try/except Exception` con `noqa: BLE001` | Errores silenciados | **BAJO** | Calidad | Loguear la excepción antes de devolver fallback. |
| TD-15 | Magic strings `"fixed"`, `"rag"` en `state.route` | Acoplamiento por string | **BAJO** | Calidad | Convertir a `Enum`. |
| TD-16 | Ingesta reembebe y re-sube **todo** en cada corrida | O(n) cada vez | **MEDIO** | Performance | Implementar indexación incremental (hash por archivo, hash por chunk). |
| TD-17 | El `SYSTEM_PROMPT` está acoplado al dominio "Geoparque Manantiales Serranos" | Migración temática costosa | **BAJO** | Diseño | Aislar aún más el prompt; permitir override por variable de entorno. |
| TD-18 | No hay `.dockerignore`, `Dockerfile`, `docker-compose`, `pyproject.toml` | Deploy manual y propenso a errores | **MEDIO** | DevOps | Crear imágenes reproducibles y `compose.yaml` con Qdrant. |
| TD-19 | `Instructions.txt` y `README.md` duplican información operativa | Documentación desactualizable | **BAJO** | Docs | Consolidar en una sola fuente. |
| TD-20 | El script de generación de PDF (`docs/generar_documentacion.py`) no tiene comando para regenerarlo desde el `Makefile` (no hay Makefile) | Difícil de mantener la doc | **BAJO** | Docs | Añadir `make docs` o equivalente. |
| TD-21 | No hay CORS/CSRF/XSRF configurados (aceptable porque no hay API HTTP) | — | **INFORMATIVO** | Seguridad | Si en el futuro se expone una API, configurar CORS restringido y CSRF. |
| TD-22 | `giana/ollama_client.py:97-100` no distingue entre 401/403/429/5xx | Mensaje de error genérico | **BAJO** | UX | Mapear códigos a mensajes accionables. |
| TD-23 | `app.py` y `start_ingest.py` no comparten módulo de estilos | Duplicación de CSS | **BAJO** | UI | Extraer a `ui/styles.py` o un archivo CSS externo. |

---

## 18. Posibles bugs

| # | Archivo / zona | Descripción | Consecuencia | Severidad |
| --- | --- | --- | --- | --- |
| B-01 | `giana/retriever.py:52-59` | El comentario dice "Si el umbral deja todo fuera pero sí había resultados, conservamos el mejor para no quedarnos sin contexto", pero el código devuelve `([], "")` y **no** conserva el mejor. | Cuando la consulta es válida pero los scores son bajos (e.g., consulta coloquial), el sistema responde **sin contexto**, lo que el `formatting.build_user_prompt` maneja como "no se encontró información específica", generando respuestas más genéricas. Posible **inconsistencia con el comentario**. | **MEDIO** — "Posible bug" o "Requiere verificación". |
| B-02 | `giana/retriever.py:46-47` | Si `search_similar` devuelve `[]` (colección vacía, error, o no existe), se devuelve `([], "")`. El código siguiente (nodo `generate` en `graph.py`) sigue y genera una respuesta "sin contexto". | No es bug en sí (es un feature), pero el usuario puede no entender por qué GIANA responde sin haber cargado documentos. | **BAJO** — UX |
| B-03 | `ingestion/load_documents.py:55-59` | Captura silenciosamente `UnicodeDecodeError, OSError, ValueError` por archivo y `continue`. | Un archivo malformado se ignora sin reportar al usuario. En modo consola, el operador no se entera. | **BAJO** — "Requiere verificación" (intencional vs. bug). |
| B-04 | `start_ingest.py:226-231` | `st.file_uploader` sin `max_upload_size` ni validación previa de tamaño. | DoS / OOM si se sube un PDF de varios GB. | **MEDIO** |
| B-05 | `giana/ollama_client.py:142-148` | `iter_lines` se procesa línea por línea; si Ollama manda más de un JSON por línea, **o** un JSON con formato no estándar, se ignora silenciosamente. | Pérdida silenciosa de tokens al final del stream en formatos atípicos. | **BAJO** — "Requiere verificación". |
| B-06 | `giana/ollama_client.py:50-51` | Si `OLLAMA_API_KEY` está presente pero **vacía** (`""`), se envía header `Authorization: Bearer ` (sin token). | El servidor responde 401; el usuario ve "Ollama respondió con error HTTP 401". `Settings.validate` no atrapa este caso (solo chequea falsy). | **BAJO** |
| B-07 | `giana/config.py:46` | `_get` retorna el primer valor no vacío entre múltiples nombres. Si `QDRANT_COLLECTION_NAME=""` (explícitamente vacío) y `QDRANT_COLLECTION="giana_documents"`, se usa el segundo. | Buen comportamiento; pero la lógica es opaca. | **INFORMATIVO** |
| B-08 | `ingestion/chunk_text.py:42-44` | Si `overlap >= chunk_size`, se corrige automáticamente a `chunk_size // 4`, pero **no** se le avisa al operador. | El operador cree estar usando 200 de overlap y en realidad está usando 225. | **BAJO** |
| B-09 | `giana/embeddings.py:48-50` | Si el texto está vacío, se devuelve un vector de ceros. **Ese vector es un punto perfectamente válido en Qdrant** y podría traer matches espurios. | En práctica, el upstream (`retriever`) chequea que la pregunta no esté vacía, así que el riesgo es bajo. Pero si `embed_texts` recibe una lista con strings vacíos, el comportamiento es "ok" (reemplaza por espacio, `giana/embeddings.py:68`). | **BAJO** — "Requiere verificación". |
| B-10 | `app.py:170-173` | `_preload_embeddings` se llama en `main`, pero `stream_giana` se invoca desde el thread del chat. Si la primera pregunta llega antes de que el preload termine, podría haber carrera. | En la práctica, Streamlit serializa, pero no es trivialmente determinista. | **BAJO** — "Requiere verificación". |
| B-11 | `start_ingest.py:201-209` | `count_chunks` se llama **antes** de indexar y embebe temporalmente para previsualizar el conteo. Si el usuario cambia `chunk_size`/`overlap` después de subir, no se recalcula hasta que vuelve a la pestaña. | Mismatch entre el conteo mostrado y el realmente indexado si se ajustan sliders entre la subida y el clic. | **BAJO** — UX. |
| B-12 | `giana/qdrant_store.py:121-153` | `search_similar` no aplica `with_vectors=False` explícitamente, pero tampoco lo necesita (solo payload). | Inofensivo. | **INFORMATIVO** |
| B-13 | `giana/qdrant_store.py:66-77` | `_stable_id` usa `text[:64]`. Si dos chunks del mismo archivo tienen los **mismos primeros 64 caracteres** (e.g., un documento muy repetitivo), se generará el **mismo ID** y se sobrescribirán. | Bajo en la práctica (chunks de 900 chars casi nunca empiezan igual), pero teóricamente posible. | **BAJO** — "Requiere verificación". |
| B-14 | `giana/retriever.py:60-62` | Si el filtro de score deja la lista vacía, **no** se llama a `format_context` con la lista original; simplemente se devuelve `([], "")`. Combinado con B-01, hay una **inconsistencia entre el comentario y la implementación**. | Genera respuestas "sin contexto" incluso cuando hay resultados parciales. | **MEDIO** (relacionado con B-01) |
| B-15 | `giana/ollama_client.py:23` | `REQUEST_TIMEOUT = 120` segundos. Si Ollama está muy lento (modelo grande, cola), el usuario espera 2 minutos y la UI queda colgada. | UX. | **BAJO** |
| B-16 | `app.py:60-78` | El CSS inyectado en `app.py` y en `start_ingest.py` redefine `:root` y selectores. Si el deploy expone ambas apps en el mismo dominio, los estilos pueden colisionar. | Cosmético. | **INFORMATIVO** |

---

## 19. Fortalezas de la arquitectura

1. **Separación clara de capas.** El grafo LangGraph está modelado de forma canónica (`StateGraph` con nodos pequeños, `state` tipado, aristas explícitas). Cualquier desarrollador familiarizado con LangGraph entiende el flujo en minutos.
2. **Configuración centralizada y validada.** `giana/config.py` ofrece defaults sensatos, múltiples alias para tolerar `.env` antiguos y un sistema de `validate()` no intrusivo.
3. **Embeddings locales sin PyTorch.** FastEmbed sobre ONNX es una elección deliberada y documentada: menor footprint, no requiere GPU, idéntica calidad de embedding. Esto facilita el deploy en hosts pequeños.
4. **Streaming real y bien implementado.** Tanto el cliente Ollama como la UI usan streaming coherentemente (`st.write_stream` + `generate_answer_stream`).
5. **Trazabilidad.** Cada chunk lleva metadatos (`source`, `chunk_index`, `path`, `origin`) que se devuelven a la UI para mostrar las fuentes. Es un RAG **explicable**.
6. **CLI y UI para la misma operación.** El operador puede indexar tanto por consola como por panel visual, con la misma función `ingest_documents` detrás.
7. **Idempotencia de la ingesta.** Los IDs derivados de `source + chunk_index + hash` permiten reindexar sin duplicar (`giana/qdrant_store.py:66-77`).
8. **Honestidad del prompt.** `SYSTEM_PROMPT` instruye explícitamente a no inventar datos concretos. Es un compromiso de diseño que el código respeta.
9. **Coste operativo bajo en embeddings.** Al ser locales, no hay costo por embedding en el proveedor LLM.
10. **Documentación didáctica excepcional.** El PDF generado por `docs/generar_documentacion.py` es una de las mejores introducciones posibles a este sistema.
11. **Sin acoplamiento al proveedor de LLM** (más allá de la URL y la API key). Cambiar de Ollama Cloud a otro proveedor solo requiere tocar `giana/ollama_client.py`.
12. **Cobertura razonable de edge cases**: texto vacío, overlap inválido, colección inexistente, error HTTP, formato de respuesta inesperado, preguntas sin contexto.

---

## 20. Mapa mental del proyecto

```mermaid
flowchart TD
    %% Actores
    U[("Visitante / Turista")]
    A[("Administrador del Geoparque")]

    %% UIs
    subgraph UI["Frontend · Streamlit"]
        APP["app.py<br/>(Chat)"]
        ING["start_ingest.py<br/>(Panel admin)"]
    end

    %% Backend logic
    subgraph G["Backend · giana/"]
        CFG["config.py<br/>settings (singleton)"]
        GPH["graph.py<br/>StateGraph"]
        GRD["guardrails.py<br/>normalize + fixed"]
        EMB["embeddings.py<br/>FastEmbed (ONNX)"]
        QDR["qdrant_store.py<br/>QdrantClient"]
        RTR["retriever.py"]
        OCL["ollama_client.py<br/>HTTP /api/chat"]
        FMT["formatting.py<br/>context + prompt"]
        PRM["prompts.py<br/>SYSTEM_PROMPT"]
        ST["state.py<br/>GianaState"]
    end

    %% Ingestion
    subgraph I["Ingesta · ingestion/"]
        EX["extract.py<br/>txt/md/pdf"]
        LD["load_documents.py"]
        CK["chunk_text.py"]
        IQ["ingest_to_qdrant.py<br/>ingest_documents()"]
    end

    %% Externos
    subgraph EXT["Servicios externos"]
        QD[("Qdrant<br/>(local o cloud)")]
        OL[("Ollama Cloud<br/>LLM remoto")]
    end

    %% Datos
    subgraph DAT["Datos"]
        FS[("data/documents/<br/>.txt .md .pdf")]
        PDFDOC[("docs/GIANA_Documentacion.pdf")]
    end

    %% Flujo visitante
    U -->|pregunta| APP
    APP -->|stream_giana| GPH
    GPH -->|normalize| GRD
    GRD -->|¿identidad?| GPH
    GPH -->|retrieve| RTR
    RTR -->|embed_text| EMB
    RTR -->|search_similar| QDR
    RTR -->|format_context| FMT
    GPH -->|build_user_prompt| FMT
    GPH -->|generate_answer_stream| OCL
    OCL -->|HTTPS POST| OL
    OL -->|stream| OCL
    OCL -->|yield chunks| GPH
    GPH -->|stream| APP
    APP -->|respuesta + fuentes| U
    GPH -.lee.-> ST
    GPH -.lee.-> PRM

    %% Flujo admin
    A --> ING
    ING -->|subir/folder| IQ
    ING -->|upload bytes| EX
    ING -->|folder| LD
    LD -->|rglob| FS
    EX -->|texto| IQ
    IQ -->|chunk_text| CK
    IQ -->|embed_texts| EMB
    IQ -->|upsert_documents| QDR
    IQ -->|ensure_collection_exists| QDR
    QDR <-->|HTTP/gRPC| QD
    ING -->|retrieve_context| RTR

    %% Config transversal
    CFG -.usado por todo.-> G
    CFG -.usado por.-> I
    CFG -.usado por.-> UI

    %% Generación de PDF de docs
    DOCGEN["docs/generar_documentacion.py<br/>(script reportlab)"] --> PDFDOC
```

### 20.1 Resumen del mapa

- **2 personas / roles:** visitante (usa el chat) y administrador (usa el panel de ingesta).
- **2 interfaces Streamlit** independientes.
- **1 paquete de lógica de IA:** `giana/` con 9 módulos cohesivos.
- **1 paquete de ingesta:** `ingestion/` con 4 módulos.
- **1 configuración centralizada** (`giana/config.py` + `.env`).
- **2 servicios externos:** Qdrant (persistencia vectorial) y Ollama Cloud (LLM).
- **1 librería local de embeddings:** FastEmbed (ONNX, en proceso).
- **1 script de generación de PDF de documentación:** `docs/generar_documentacion.py`.

### 20.2 Dependencias entre módulos (grafo simplificado)

```mermaid
flowchart LR
    config --> embeddings
    config --> qdrant_store
    config --> ollama_client
    config --> formatting
    embeddings --> retriever
    qdrant_store --> retriever
    formatting --> retriever
    retriever --> graph
    guardrails --> graph
    formatting --> graph
    ollama_client --> graph
    prompts --> graph
    state --> graph
    graph --> __init__
    config --> ingestion
    embeddings --> ingestion
    qdrant_store --> ingestion
    extract --> load_documents
    chunk_text --> ingestion
    app --> graph
    start_ingest --> ingestion
    start_ingest --> retriever
    start_ingest --> qdrant_store
```

---

## 21. Tabla final de hallazgos

> Ordenada de mayor a menor prioridad. Severidades: **CRÍTICO > ALTO > MEDIO > BAJO > INFORMATIVO**. (No se detectaron hallazgos CRÍTICOS en esta auditoría.)

| Prioridad | Área | Hallazgo | Impacto | Recomendación |
| --- | --- | --- | --- | --- |
| **ALTO** | Seguridad / Acceso | No hay autenticación ni control de acceso en `app.py` ni en `start_ingest.py` (S-1) | Cualquier persona con acceso a la URL puede chatear, ingerir y borrar la colección, consumiendo API paga de Ollama | Requerir autenticación (basic auth, OAuth, IP allowlist) antes de exponer el panel admin; restringir el chat con rate limiting |
| **ALTO** | Seguridad / Coste | No hay rate limiting (S-2) | Posible abuso y sobrecostos | Añadir throttling por IP/usuario, idealmente en un proxy o middleware |
| **ALTO** | Calidad / Riesgo | Ausencia total de tests automatizados (TD-01) | Cualquier refactor puede romper el grafo o la ingesta sin detección | Introducir `pytest` con fixtures y mocks; priorizar `guardrails`, `retriever`, `formatting`, `chunk_text`, `graph` |
| **ALTO** | Dependencias | `requirements.txt` sin versiones pinneadas (TD-02) | Builds no reproducibles, regresiones silenciosas | Adoptar `pip-tools`/`uv`/`poetry` con lockfile |
| **MEDIO** | Seguridad / UI | `start_ingest.py` no limita tamaño de archivo subido (S-3, B-04, TD-06) | DoS por memoria/CPU | Validar `archivo.size` y mostrar warning; rechazar > N MB |
| **MEDIO** | Seguridad / Parser | Dependencia de `pypdf` sin pin y sin renovación periódica (S-4) | CVEs conocidos en parsers PDF | Pin de versión, actualizar y revisar advisories |
| **MEDIO** | Seguridad / Operación | `reset_collection` con un solo checkbox + botón (S-6, TD-08) | Borrado accidental | Confirmación tipeada o `st.dialog` con doble paso |
| **MEDIO** | Seguridad / Privacidad | El contexto y el prompt se envían a Ollama Cloud (S-7) | Si los documentos son sensibles, hay riesgo de fuga | Evaluar LLM on-prem o anonimizar el contexto |
| **MEDIO** | RAG / Calidad | `retriever.retrieve_context` descarta **todos** los documentos si ninguno pasa el umbral (B-01, B-14, TD-11) | Respuestas "sin contexto" cuando hay match parcial, contradice el comentario del código | Conservar el mejor resultado como fallback cuando haya matches y ninguno supere el umbral |
| **MEDIO** | RAG / Calidad | Chunking por caracteres sin respetar párrafos (TD-10) | Pérdida de coherencia semántica en los chunks | Usar splitter recursivo o por oraciones |
| **MEDIO** | Performance | Reindexación siempre completa (TD-16) | O(n) embeddings en cada corrida | Indexación incremental basada en hash de archivo/contenido |
| **MEDIO** | Observabilidad | No hay `logging` estructurado, ni health check, ni métricas (TD-12, TD-13) | Ceguera operativa | Adoptar `logging` JSON + healthcheck + export de métricas básico |
| **MEDIO** | DevOps | No hay Dockerfile / docker-compose / pyproject.toml (TD-18) | Deploy manual, no reproducible | Crear imágenes Docker y `compose.yaml` (con Qdrant) |
| **MEDIO** | Dependencias | `reportlab` mezclado con dependencias de runtime (TD-05) | Confusión al instalar | Separar `requirements-runtime.txt` y `requirements-docs.txt` |
| **BAJO** | Dependencias | `pydantic` y `typing-extensions` en `requirements.txt` sin import explícito (TD-03, TD-04) | Posible redundancia | Verificar y limpiar |
| **BAJO** | Seguridad | No hay validación de MIME; se confía en la extensión (S-5) | Inofensivo en la práctica, pero formalizable | Validar con `python-magic` o confiar en Streamlit |
| **BAJO** | RAG | `format_context` corta por caracteres sin medir tokens (TD-09) | Posible overflow menor | Considerar tokenizador para medir presupuesto real |
| **BAJO** | Calidad | Magic strings `"fixed"`/`"rag"` en `state.route` (TD-15) | Acoplamiento por string | Convertir a `Enum` |
| **BAJO** | Calidad | `try/except Exception` con `noqa: BLE001` (TD-14) | Errores silenciados | Loguear antes de devolver fallback |
| **BAJO** | UX | Mensaje de error HTTP de Ollama no diferencia 401/403/429/5xx (TD-22) | UX confusa ante errores comunes | Mapear códigos a mensajes accionables |
| **BAJO** | UX | Duplicación de estilos entre `app.py` y `start_ingest.py` (TD-23) | Mantenimiento de CSS duplicado | Extraer a módulo común |
| **BAJO** | Datos | `_stable_id` puede colisionar si dos chunks empiezan igual (B-13) | Teóricamente posible, improbable en práctica | Incluir `len(text)` o hash completo en el digest |
| **BAJO** | Operación | `Instructions.txt` y `README.md` duplican info operativa (TD-19) | Documentación desactualizable | Consolidar en una sola fuente |
| **BAJO** | Operación | `chunk_text` corrige `overlap` sin avisar (B-08) | Operador cree usar 200, en realidad usa otro valor | Mostrar el valor efectivo en la UI |
| **INFORMATIVO** | Seguridad | `giana/ollama_client.py` trunca la respuesta HTTP a 300 chars (S-10) | Positivo: evita filtrar tokens en logs | Mantener |
| **INFORMATIVO** | Diseño | `SYSTEM_PROMPT` acoplado al dominio del geoparque (TD-17) | Migración temática costosa | Aislar aún más, permitir override por env var |
| **INFORMATIVO** | Frontend | `app.py` y `start_ingest.py` redefinen CSS global (B-16) | Cosmético | Usar selectores con scope o archivo CSS externo |
| **INFORMATIVO** | Config | `.env.example` con valores no sensibles específicos del modelo (S-9) | Aceptable; cualquier rotación exige edit manual | Documentar procedimiento de rotación |
| **INFORMATIVO** | HTTP | `Authorization: Bearer ` (vacío) si la API key es string vacío (B-06) | El servidor responde 401; aceptable | Validar longitud mínima de la key |

---

### Anexo: mapa de archivos auditados (referencia rápida)

- Raíz: `app.py`, `start_ingest.py`, `requirements.txt`, `.env.example`, `.flake8`, `.gitignore`, `README.md`, `Instructions.txt`.
- `giana/`: `__init__.py`, `config.py`, `embeddings.py`, `qdrant_store.py`, `retriever.py`, `ollama_client.py`, `guardrails.py`, `formatting.py`, `prompts.py`, `state.py`, `graph.py`.
- `ingestion/`: `__init__.py`, `extract.py`, `load_documents.py`, `chunk_text.py`, `ingest_to_qdrant.py`.
- `data/documents/`: `.gitkeep` (carpeta reservada, vacía en el repo).
- `docs/`: `generar_documentacion.py`, `GIANA_Documentacion.pdf` (entregable versionado, no auditado en detalle; se inspeccionó el script que lo genera).

### Anexo: archivos no encontrados (y por qué importa)

- **No hay** `Dockerfile`, `docker-compose.yml`, `compose.yaml`, `Dockerfile.*`, `.dockerignore`.
- **No hay** `.github/`, `.gitlab-ci.yml`, `Jenkinsfile`, `.circleci/`.
- **No hay** `pyproject.toml`, `setup.py`, `setup.cfg`, `Pipfile`, `poetry.lock`, `uv.lock`.
- **No hay** `tests/`, `test/`, `pytest.ini`, `tox.ini`, `noxfile.py`, `Makefile`.
- **No hay** `mypy.ini`, `pyrightconfig.json`, `.bandit`, `.ruff.toml`, `pyproject.toml` con configuración de linters (más allá de `.flake8` con un único ajuste).
- **No hay** `nginx.conf`, `Caddyfile`, `traefik.yml` u otra configuración de proxy.
- **No hay** migraciones ni versionado del esquema de Qdrant.
- **No hay** `LICENSE`.

> Estas ausencias son consistentes con un proyecto de prototipo maduro / producto interno, pero marcan el camino de profesionalización si se quisiera llevar a producción multi-tenant.
