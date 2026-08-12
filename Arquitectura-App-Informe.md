# Arquitectura de GIANA · Informe completo

> Asistente conversacional RAG del **Geoparque Manantiales Serranos** (Lavalleja, Uruguay).
> Este informe describe cómo está construido el sistema a fecha de redacción, archivo
> por archivo, cómo interactúan las partes y cuál es el flujo completo de una pregunta.

---

## 1. Visión general

GIANA es una asistente de viajes que responde preguntas del usuario **solo con
información verificada** que previamente se indexó en una base de datos vectorial.
Combina:

| Capa | Tecnología | Rol |
| --- | --- | --- |
| UI | **Streamlit** | Chat web, selector Texto/Voz, reproductor de audio |
| Orquestación | **LangGraph** (StateGraph) | Grafo determinista de nodos |
| Base vectorial | **Qdrant** | Almacena embeddings y hace búsqueda semántica |
| Embeddings | **FastEmbed ONNX** | Texto → vectores de 384 dim, sin PyTorch |
| LLM (razonamiento) | **Featherless AI** con `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | Genera la respuesta textual |
| TTS (voz) | **Featherless AI** con `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Convierte el texto del LLM en audio |
| Configuración | `.env` + `python-dotenv` | Desacopla proveedor, modelos y voz del código |

Principio arquitectónico central: **GIANA, proveedor de inferencia y modelo son tres
conceptos desacoplados**. Cambiar el LLM o la voz solo requiere editar `.env` y reiniciar.

---

## 2. Estructura del proyecto

```
RAG-doll/
├── app.py                  # UI Streamlit del chat (Texto/Voz)
├── start_ingest.py         # UI Streamlit del panel de ingesta
├── test_tts.py             # Diagnóstico autónomo del endpoint TTS de Featherless
├── .env                    # Configuración (NO se versiona)
├── .env.example            # Plantilla de configuración
├── requirements.txt
├── README.md
│
├── giana/                  # Lógica del asistente (paquete)
│   ├── __init__.py         # Expone ask_giana / stream_giana
│   ├── config.py           # Configuración centralizada + validación
│   ├── prompts.py          # Personalidad y reglas de GIANA
│   ├── state.py            # Estado compartido del grafo
│   ├── embeddings.py       # FastEmbed: texto → vectores
│   ├── qdrant_store.py     # Cliente Qdrant + operaciones
│   ├── retriever.py        # Embeddings + búsqueda semántica
│   ├── guardrails.py       # Respuestas fijas deterministas
│   ├── formatting.py       # Formateo de contexto y prompt
│   ├── ai_client_config.py # Cliente LLM (Nemotron vía Featherless)
│   ├── tts_client.py       # Cliente TTS (Qwen3-TTS vía Featherless)
│   └── graph.py            # Orquestación LangGraph + streaming
│
├── ingestion/             # Indexación de documentos
│   ├── __init__.py
│   ├── load_documents.py   # Lee .txt/.md/.pdf de data/documents/
│   ├── extract.py         # Extracción de texto (pypdf para PDF)
│   ├── chunk_text.py       # División en chunks con solapamiento
│   └── ingest_to_qdrant.py# Pipeline de ingesta + script CLI
│
└── data/
    ├── documents/          # Documentos a indexar (no versionados)
    └── voices/             # Referencias de voz opcionales (no versionadas)
```

---

## 3. Configuración centralizada — `giana/config.py`

Es el **único punto** que lee el `.env`. Todas las demás módulos importan `settings`
desde aquí, evitando `os.getenv(...)` disperso.

### Responsabilidades
- Localiza la raíz del proyecto y carga `.env` con `python-dotenv`.
- Define la clase `Settings` con todos los parámetros agrupados:
  - **Featherless (LLM)**: API key, base URL, modelo base, modelo de herramientas,
    modelo fallback, temperatura, max tokens, top p, nombre y URL de la app.
  - **Featherless (TTS)**: habilitado, modelo TTS, voz, idioma, modo por defecto,
    formato de salida, timeout, rutas de referencia de voz.
  - **Qdrant**: URL, API key, nombre de colección.
  - **Embeddings**: nombre del modelo y dimensionalidad.
  - **Recuperación**: TOP_K, score threshold, máximo de caracteres de contexto.
- `validate()` devuelve advertencias amigables si faltan variables críticas
  (API key, URL base, modelo base, URL de Qdrant, etc.).
- Expone un singleton `settings` y `get_settings()`.

### Variable de entorno clave
El `.env` separa tres conceptos:
```env
FEATHERLESS_API_KEY=...
FEATHERLESS_BASE_URL=https://api.featherless.ai/v1
FEATHERLESS_MODEL_BASE=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
FEATHERLESS_MODEL_TTS=Qwen/Qwen3-TTS-12Hz-1.7B-Base
FEATHERLESS_TTS_VOICE=Serena
```
Para cambiar de LLM o de voz basta editar estas variables y reiniciar Streamlit.

---

## 4. Cliente LLM — `giana/ai_client_config.py`

Encapsula toda la comunicación con Featherless para el modelo de lenguaje.

### Excepción
- `AIClientError`: error agnóstico al proveedor (no acoplado a Ollama ni a Nemotron).

### Helpers internos
- `_configured_model(model)`: selecciona el modelo (parámetro o `settings.featherless_model_base`).
- `_base_url()`: devuelve la URL base saneada.
- `_build_chat_url()`: `{base}/chat/completions` (formato OpenAI-compatible).
- `_build_headers()`: Authorization Bearer + Content-Type + X-Title + HTTP-Referer
  opcional. Nunca imprime la API key.
- `_build_payload(system, user, stream, model)`: cuerpo OpenAI Chat Completions con
  temperatura, top p, max tokens y flag de stream.

### Funciones públicas
- `generate_answer(system, user, model=None) -> str`: respuesta completa (no streaming).
- `generate_answer_stream(system, user, model=None) -> Iterator[str]`: generador que
  va entregando fragmentos de texto a medida que el servidor produce SSE.
  - Fuerza `response.encoding = "utf-8"` para evitar mojibake (`QuÃ©` en vez de `Qué`).
  - Decodifica bytes con UTF-8 explícito.
  - Detecta el evento `[DONE]` que cierra el stream.
- `get_model_info(model=None) -> dict`: `GET /models/{id}`.
- `validate_model_availability(model=None) -> dict`: cachea con `lru_cache` la
  disponibilidad remota (existe, activo, plan). No se llama por cada mensaje.
- `get_plan_details() -> dict`: `GET /plan` bajo demanda.

### Por qué importa
El resto de GIANA no conoce detalles de la API de Featherless. LangGraph solo llama
a `generate_answer` o `generate_answer_stream`.

---

## 5. Cliente TTS — `giana/tts_client.py`

Encapsula la síntesis de voz con Featherless usando el modelo configurado.

### Excepción
- `TTSClientError(message, code, status_code)`: incluye el código de error del
  proveedor (`invalid_voice`, `capacity_exhausted`, `insufficient_credits`, etc.)
  y el HTTP status, para que la UI pueda dar mensajes diferenciados.

### Estructura de retorno
```python
@dataclass(frozen=True)
class TTSResult:
    audio: bytes
    content_type: str
    format: str        # mp3, wav, ogg, flac, bin
    model: str
    voice: str
```

### Funciones
- `prepare_text_for_speech(text) -> str`: limpia Markdown (negritas, encabezados,
  bullets, código, URLs) **sin alterar el contenido** y preservando UTF-8
  (tildes, `¿`, `¡`, `ñ`).
- `get_tts_status() -> dict`: cachea validación del modelo TTS y reporta
  referencias de voz configuradas.
- `generate_speech(text, voice=None) -> TTSResult`:
  1. Prepara el texto.
  2. Selecciona voz (parámetro o `settings.featherless_tts_voice`; por defecto `Serena`).
  3. `POST /audio/speech` con `{"model": ..., "input": ..., "voice": ...}`.
  4. Valida HTTP 200, que existan bytes y que el Content-Type sea de audio.
  5. Detecta formato por magic bytes (RIFF/WAVE, ID3, OggS, fLaC) o MIME.
  6. Devuelve `TTSResult` con el audio en memoria.
- Registra en log `[TTS] model=... voice=... status=... bytes=... elapsed=...`
  **sin nunca** incluir la API key ni headers de Authorization.

### Reutilización de `ai_client_config`
Importa `_base_url` y `_build_headers` para no duplicar la configuración Featherless.

---

## 6. Cerebro de comportamiento — `giana/prompts.py`

Define quién es GIANA y cómo responde:
- `SYSTEM_PROMPT`: identidad, tono rioplatense, reglas de honestidad, uso del contexto,
  ejemplos de estilo. Es el prompt del sistema que se envía al LLM.
- `FALLBACK_ANSWER`: frase de respaldo solo si el modelo no devuelve nada o falla.
- `FIXED_ANSWER_GIANA`: respuesta fija de identidad (la devuelven los guardrails).

No contiene lógica de aplicación, solo texto de prompt engineering.

---

## 7. Estado del grafo — `giana/state.py`

Define `GianaState`, un `TypedDict(total=False)` que viaja por los nodos:

| Campo | Tipo | Significado |
| --- | --- | --- |
| `question` | str | Pregunta original del usuario |
| `normalized_question` | str | Pregunta limpia (minúsculas, sin tildes/signos) |
| `retrieved_docs` | list | Documentos recuperados de Qdrant |
| `context` | str | Contexto formateado para el prompt |
| `answer` | str | Respuesta final |
| `route` | str | `"fixed"` o `"rag"` |
| `error` | Optional[str] | Mensaje de error si lo hubo |

`total=False` permite que los campos se vayan completando durante el recorrido.

---

## 8. Embeddings — `giana/embeddings.py`

Convierte texto en vectores usando **FastEmbed** (ONNX Runtime, sin PyTorch).

- `_get_model()`: cachea el modelo `TextEmbedding` una sola vez.
- `embed_text(text) -> list[float]`: vector de un texto (384 dim). Devuelve ceros
  si el texto está vacío para no romper la búsqueda.
- `embed_texts(texts) -> list[list[float]]`: embeddings en lote (más eficiente para
  la ingesta).

No sabe nada de Qdrant ni del LLM.

---

## 9. Base vectorial — `giana/qdrant_store.py`

Cliente y operaciones de Qdrant:

- `get_qdrant_client()`: singleton del cliente (local o cloud).
- `ensure_collection_exists()`: crea la colección con 384 dim y distancia Cosine
  si no existe. Nunca borra datos automáticamente.
- `upsert_documents(chunks)`: inserta/actualiza chunks con ID estable (hash SHA-256
  de fuente + índice + texto) para no duplicar al reindexar.
- `search_similar(vector, top_k)`: busca los `top_k` más parecidos.
- `count_points()`, `collection_info()`: métricas seguras para la UI (sin secretos).
- `reset_collection()`: borra y recrea la colección (solo con confirmación expresa).

No conoce la interfaz ni el proveedor de IA.

---

## 10. Recuperación — `giana/retriever.py`

Orquesta la capa de búsqueda del RAG:

`retrieve_context(question, top_k=None) -> (docs, context_text)`

1. Convierte la pregunta en vector con `embed_text`.
2. Busca en Qdrant con `search_similar`.
3. Filtra por `SCORE_THRESHOLD` para descartar fragmentos poco relevantes.
4. Formatea los relevantes con `format_context`.

No llama al LLM; eso lo hace `ai_client_config`.

---

## 11. Guardrails — `giana/guardrails.py`

Reglas deterministas **anteriores** al RAG:
- `normalize_question(question)`: minúsculas, sin tildes, sin signos.
- `answer_fixed_question(normalized_question)`: devuelve respuesta fija para
  identidad ("quien sos", "que eres", etc.) o `None` para seguir el RAG.

No llama a Qdrant ni al LLM: solo compara texto.

---

## 12. Formateo — `giana/formatting.py`

- `format_context(documents)`: convierte la lista de documentos en un texto legible
  con separadores `[Documento 1 | fuente: ...]`, respetando `MAX_CONTEXT_CHARS`.
- `build_user_prompt(question, context)`: construye el mensaje de usuario final.
  Con contexto: lo pone entre `<contexto>` y la pregunta al final. Sin contexto:
  pide al modelo que responda como guía local, con honestidad y sin inventar.

---

## 13. Orquestación — `giana/graph.py`

El corazón del flujo. Usa LangGraph para un RAG determinista.

### Grafo
```
START → normalize → fixed_answer → [condicional]
                                   ├─ hay respuesta fija → END
                                   └─ no → retrieve → generate → END
```

### Nodos
- `normalize_node`: limpia la pregunta.
- `fixed_answer_node`: comprueba identidad; si coincide, escribe `answer` y route `"fixed"`.
- `retrieve_node`: llama a `retrieve_context`. Si Qdrant falla, registra el error en
  log del servidor, deja contexto vacío y marca `error` con un mensaje amigable.
  El flujo **no se rompe**: GIANA puede seguir respondiendo sin fuentes.
- `generate_node`: construye el user prompt y llama a `generate_answer`.

### Puntos de entrada
- `ask_giana(question) -> dict`: ejecuta el grafo completo y devuelve
  `{answer, retrieved_docs, context, error}`. Captura excepciones para que la UI
  nunca se rompa.
- `stream_giana(question, holder=None) -> generator[str]`: versión streaming.
  1. Respuestas fijas se devuelven enteras (no gastan modelo ni Qdrant).
  2. Recupera contexto (no streaming). Si falla Qdrant, rellena `holder["retrieval_warning"]`
     y `holder["error"]` con mensajes amigables, y continúa sin contexto.
  3. Genera la respuesta con `generate_answer_stream` y va haciendo `yield` de cada chunk.

El `holder` es un dict que la UI usa para obtener metadatos (documentos, contexto,
errores) una vez terminada la generación.

### Degradación elegante
- Qdrant caído: el chat sigue funcionando con Featherless sin contexto; la UI muestra
  una advertencia discreta.
- LLM caído: se devuelve una frase amigable y el error queda en el log.

---

## 14. Ingesta — `ingestion/`

Pipeline de indexación de documentos (independiente del chat):

- `load_documents.py`: recorre `data/documents/` y devuelve
  `{text, source, metadata}` para `.txt`, `.md` y `.pdf`.
- `extract.py`: extracción de texto. PDF con `pypdf`; TXT/MD con decodificación UTF-8.
- `chunk_text.py`: divide texto en chunks de `chunk_size` caracteres con `overlap`.
- `ingest_to_qdrant.py`:
  - `build_chunks(documents, chunk_size, overlap)`: divide documentos en chunks.
  - `ingest_documents(documents, ...)`: genera embeddings con `embed_texts`,
    asegura la colección y hace upsert. Reporta progreso a una UI opcional.
  - `ingest_from_folder()`: carga desde `data/documents/` e indexa.
  - `main()`: script CLI `python -m ingestion.ingest_to_qdrant`.

### Panel de ingesta — `start_ingest.py`
UI Streamlit para:
- Subir archivos o usar la carpeta local.
- Ajustar chunk size y overlap con deslizadores.
- Ver documentos válidos y chunks estimados.
- Indexar con barra de progreso.
- Administrar la colección (vaciar con confirmación).
- Probar búsqueda semántica.

---

## 15. Interfaz de chat — `app.py`

UI Streamlit del chat. **Solo UI**: la lógica vive en `giana/`.

### Componentes
- `inject_styles()`: estilos CSS (hero, chips, animaciones de pensando, preparando
  voz, barras de ecualizador).
- `_preload_embeddings()`: calienta el modelo de embeddings en caché para acelerar
  la primera respuesta.
- `render_sidebar()`: información de GIANA + advertencias de configuración + estado
  del modo Voz (validación del modelo TTS, referencias opcionales).
- `init_history()` / `render_history()`: historial en `st.session_state.messages`.
- `render_sources(docs)`: fuentes plegadas.
- `render_thinking()`: HTML animado "GIANA está pensando".
- `render_voice_preparing()`: HTML animado "GIANA está preparando su voz".
- `render_audio_player(result, player_id)`: reproductor HTML5 embebido con
  `streamlit.components.v1.html`. El audio se incrusta como `data:` base64 (en memoria,
  sin archivos temporales). El ecualizador responde a eventos **reales** del elemento
  `<audio>`: `play`, `playing`, `pause`, `ended`. Intenta autoplay y, si el navegador
  lo bloquea, deja visible el botón Play.
- `voice_error_message(error)`: traduce `invalid_voice`, `capacity_exhausted`,
  `insufficient_credits` y otros errores a mensajes amigables sin perder la
  respuesta de Nemotron.
- `init_response_mode()` / `render_response_mode()`: selector persistente
  `💬 Texto` / `🔊 Voz` (usa `st.segmented_control` si está disponible; fallback a
  `st.radio` horizontal). La selección se guarda en `st.session_state.response_mode`.

### Flujo de una pregunta
1. El usuario escribe en `st.chat_input`.
2. Se muestra el mensaje del usuario y se guarda en el historial.
3. Dentro de `st.chat_message("assistant")`:
   - Se crea un placeholder `thinking` con la animación "pensando".
   - **Modo Texto**: se consume `stream_giana` con `st.write_stream`, que renderiza
     los chunks a medida que llegan. La animación desaparece con el primer chunk.
   - **Modo Voz**: se genera el texto completo con `stream_giana` (sin streaming
     visible), se reemplaza la animación por "preparando su voz", se llama a
     `generate_speech(respuesta)` y se renderiza el reproductor. La transcripción
     queda en un `st.expander`. Si TTS falla, se muestra la transcripción abierta
     y un aviso.
4. Se muestran fuentes, advertencias de Qdrant y detalles técnicos colapsados.
5. Se guarda la respuesta en el historial con `response_mode`.

El modo Texto **conserva el streaming**; el modo Voz genera el texto primero y
luego sintetiza audio. Nemotron genera el contenido en ambos modos; Qwen3-TTS solo
transforma ese contenido en voz.

---

## 16. Diagnóstico TTS — `test_tts.py`

Script autónomo (`python test_tts.py`) que investiga capacidades TTS de Featherless:
- Carga `.env` y usa `FEATHERLESS_API_KEY`, `FEATHERLESS_BASE_URL` y
  `FEATHERLESS_MODEL_TTS` (fallback a `hexgrad/Kokoro-82M`).
- Redacta secretos recursivamente antes de imprimir.
- Prueba `GET /models/{id}`, listados, `POST /audio/speech`, `chat/completions`,
  `completions` y `OPTIONS` de rutas candidatas.
- Detecta audio binario por magic bytes y Content-Type, y guarda
  `test_tts_output.*` si recibe audio.
- Imprime un diagnóstico final con conclusiones basadas exclusivamente en las
  respuestas reales de la API.

No modifica GIANA; sirvió para confirmar que el endpoint `/audio/speech` existe y
que la voz `Serena` es válida para `Qwen3-TTS`.

---

## 17. Flujo completo de una pregunta (modo Voz)

```
Usuario escribe "¿Qué lugares con agua puedo visitar?"
        │
        ▼
app.py  → st.chat_input
        │
        ▼
st.session_state.response_mode == "voice"
        │
        ▼
stream_giana(pregunta, holder)   ─── giana/graph.py
        │
        ├─ normalize_question (guardrails)
        ├─ answer_fixed_question → ¿identidad? Si sí, devuelve fija.
        ├─ retrieve_context (retriever)
        │     ├─ embed_text (FastEmbed) → vector 384 dim
        │     └─ search_similar (Qdrant) → docs + scores
        │         (si Qdrant falla, continúa sin contexto)
        ├─ build_user_prompt (formatting)
        └─ generate_answer_stream (ai_client_config)
              │
              └─ POST /v1/chat/completions  (Featherless, Nemotron)
                    stream SSE → yield de chunks → texto completo
        │
        ▼
app.py: respuesta textual completa
        │
        ▼
"🎙️ GIANA está preparando su voz"
        │
        ▼
generate_speech(respuesta)   ─── giana/tts_client.py
        ├─ prepare_text_for_speech (limpieza Markdown segura)
        └─ POST /v1/audio/speech  (Featherless, Qwen3-TTS, voz Serena)
              → bytes de audio + Content-Type
        │
        ▼
render_audio_player(TTSResult)
        ├─ base64 incrustado en <audio> HTML5
        ├─ autoplay si el navegador lo permite
        └─ ecualizador vinculado a eventos reales play/pause/ended
        │
        ▼
"🔊 GIANA está hablando"  →  reproduce  →  "Reproducción finalizada"
        │
        ▼
Fuentes + Ver transcripción (expander) + historial
```

---

## 18. Flujo completo de una pregunta (modo Texto)

```
Usuario escribe
        │
        ▼
stream_giana(pregunta, holder)
        │
        ├─ normalize / fixed_answer
        ├─ retrieve_context (Qdrant)
        ├─ build_user_prompt
        └─ generate_answer_stream → POST /chat/completions SSE
        │
        ▼
st.write_stream(...)  →  renderiza chunks en vivo
        │
        ▼
Fuentes + detalles técnicos + historial
```

El streaming es bloque de texto progresivo; la animación "pensando" desaparece con
el primer fragmento.

---

## 19. Manejo de errores y degradación

| Fallo | Comportamiento |
| --- | --- |
| Falta API key / modelo | `settings.validate()` advierte en la sidebar |
| Qdrant caído | `retrieve_node`/`stream_giana` registran en log, continúan sin contexto y muestran aviso discreto |
| LLM caído | Frase amigable + error en detalles técnicos colapsados |
| Streaming mojibake | `ai_client_config` fuerza UTF-8 en SSE |
| TTS `invalid_voice` | Aviso "La voz configurada no está disponible" + transcripción |
| TTS `capacity_exhausted` / 503 | "Servicio temporalmente ocupado" + transcripción |
| TTS `insufficient_credits` / 402 | "Sin créditos disponibles" + transcripción |
| TTS error genérico | "No pude generar la voz" + transcripción abierta |
| Autoplay bloqueado | Reproductor visible con botón Play |

Ningún error técnico crudo (WinError, stack, headers) se muestra directamente en el
chat principal; los detalles quedan colapsados.

---

## 20. Seguridad

- La API key **nunca** se imprime ni se loguea.
- `ai_client_config` y `tts_client` no exponen headers de Authorization en logs.
- `test_tts.py` redacta recursivamente claves sensibles y URLs con credenciales.
- `.env` está en `.gitignore`; `.env.example` no contiene secretos.
- `data/voices/` y `data/documents/` no se versionan (solo `.gitkeep`).

---

## 21. Dependencias

```
streamlit          # UI
python-dotenv      # .env
qdrant-client      # base vectorial
fastembed          # embeddings ONNX
langgraph          # orquestación
requests           # cliente HTTP de Featherless (LLM y TTS)
pydantic
typing-extensions
pypdf              # extracción de PDF en ingesta
reportlab          # generador del PDF de documentación
```

No se usa el SDK de OpenAI: Featherless es compatible con el formato OpenAI
Chat Completions, y `requests` basta para LLM y TTS. No hay PyTorch ni modelos locales.

---

## 22. Cómo cambiar proveedor, modelo o voz

Todo se hace desde `.env`, sin tocar Python:

```env
# Cambiar el LLM
FEATHERLESS_MODEL_BASE=otro/modelo

# Cambiar la voz de GIANA
FEATHERLESS_TTS_VOICE=Vivian      # alternativas: Sohee, Ono_anna, Aiden, Dylan, Eric, Ryan, Uncle_fu

# Cambiar el modelo TTS
FEATHERLESS_MODEL_TTS=otro/modelo-tts
```

Reiniciar Streamlit y la nueva configuración surte efecto.

---

## 23. Limitaciones y estado actual

- **Qdrant local** debe estar iniciado en `http://localhost:6333`. Si no lo está,
  GIANA responde sin contexto RAG y avisa.
- **Featherless TTS** responde correctamente al endpoint `/audio/speech` con la voz
  `Serena`. La integración está implementada y validada sintácticamente.
- El audio se mantiene en memoria por respuesta; no se acumulan archivos en disco.
- Las referencias de voz (`data/voices/giana_reference.wav` y `.txt`) son opcionales
  y no se incluyen en el repositorio.

---

## 24. Resumen de responsabilidades por archivo

| Archivo | Responsabilidad única |
| --- | --- |
| `giana/config.py` | Leer `.env` y validar configuración |
| `giana/ai_client_config.py` | Hablar con Featherless para LLM (chat/stream/metadata) |
| `giana/tts_client.py` | Hablar con Featherless para TTS (`/audio/speech`) |
| `giana/graph.py` | Orquestar el RAG con LangGraph y exponer streaming |
| `giana/prompts.py` | Definir personalidad y reglas de GIANA |
| `giana/state.py` | Definir el estado del grafo |
| `giana/embeddings.py` | Convertir texto en vectores con FastEmbed |
| `giana/qdrant_store.py` | Operar Qdrant (upsert, search, info) |
| `giana/retriever.py` | Recuperar contexto (embeddings + Qdrant) |
| `giana/guardrails.py` | Respuestas fijas deterministas |
| `giana/formatting.py` | Formatear contexto y prompt de usuario |
| `ingestion/*` | Leer, trocear, embeber y subir documentos |
| `start_ingest.py` | UI de ingesta |
| `app.py` | UI del chat (Texto/Voz) |
| `test_tts.py` | Diagnóstico autónomo de TTS |

---

## 25. Principio fundamental

```
GIANA            → contenido / razonamiento  → Nemotron
                                         (Featherless AI)

presentación     → Texto o Voz              → Qwen3-TTS
                                         (Featherless AI)
```

Nemotron **piensa**. Qwen3-TTS **habla**. GIANA hace ambas cosas, y el usuario
elige cómo quiere recibir la respuesta con un selector en la interfaz.