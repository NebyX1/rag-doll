# GIANA · Asistente de Voz Híbrido | Geoparque Manantiales Serranos

GIANA es un asistente de voz conversacional **RAG** especializado en el
**Geoparque Manantiales Serranos** (Lavalleja, Uruguay). Opera con una
arquitectura **híbrida**: la inferencia de audio y embeddings corre
**localmente en GPU NVIDIA**, mientras que el LLM vive en la nube.

## Arquitectura

```
MICRÓFONO (navegador)
    ↓ WAV mono 16 kHz
Parakeet TDT 0.6B v3          (GPU LOCAL · STT)
    ↓ transcripción español
Qwen3-Embedding 0.6B           (GPU LOCAL · embeddings 1024 dim)
    ↓ vector
Qdrant local                  (búsqueda semántica)
    ↓ contexto RAG
Qwen2.5-3B-Instruct             (FEATHERLESS AI · LLM cloud)
    ↓ respuesta textual
Kokoro-82M                     (GPU LOCAL · TTS español)
    ↓ audio WAV
REPRODUCTOR (navegador)
```

| Capa | Tecnología | Dónde |
| --- | --- | --- |
| STT | NVIDIA Parakeet TDT 0.6B v3 (`nvidia/parakeet-tdt-0.6b-v3`) | GPU local (fp16) |
| Embeddings | Qwen3-Embedding 0.6B (`Qwen/Qwen3-Embedding-0.6B`) | GPU local (fp16, 1024 dim) |
| Base vectorial | Qdrant | Local (`http://localhost:6333`) |
| LLM | Qwen2.5-3B-Instruct (`Qwen/Qwen2.5-3B-Instruct`) | Featherless AI (cloud) |
| TTS | Kokoro-82M (`hexgrad/Kokoro-82M`, voz `ef_dora`) | GPU local |
| UI | Streamlit (voice-first) | Local |
| Orquestación | LangGraph | Local |

**Principio**: Featherless SOLO ejecuta el LLM. STT, embeddings y TTS son 100% locales.

## Requisitos

- **GPU NVIDIA** con ≥ 6 GB VRAM (probado en RTX 3050 8 GB).
- **Driver NVIDIA** compatible con CUDA 12.1+.
- **Python 3.11** (recomendado; no 3.14 por compatibilidad CUDA/Kokoro).
- **PyTorch CUDA** (no CPU).
- **Qdrant** local (Docker o binario) en `http://localhost:6333`.
- **espeak-ng** (para fonetización española de Kokoro; en Windows, descargar de
  https://github.com/espeak-ng/espeak-ng/releases y agregar al PATH).
- **FFmpeg** (opcional, solo para benchmarks/tests con audio de prueba).

## Instalación

```bash
# 1. Crear entorno virtual con Python 3.11
python -m venv .venv
.venv\Scripts\activate  # Windows

# 2. Actualizar pip
python -m pip install --upgrade pip

# 3. Instalar PyTorch CUDA 12.1 (PRIMERO)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. Instalar el resto
pip install -r requirements.txt

# 5. Verificar CUDA
python test_gpu.py
# Debe mostrar: CUDA READY

# 6. Configurar .env
copy .env.example .env
# Editar .env y completar FEATHERLESS_API_KEY
```

## Configuración (.env)

Variables clave (ver `.env.example` para el completo):

```env
# CUDA
LOCAL_AI_DEVICE=cuda
LOCAL_AI_REQUIRE_CUDA=true
GPU_RESIDENCY_MODE=all          # o "sequential" si hay OOM

# STT
STT_MODEL=nvidia/parakeet-tdt-0.6b-v3
STT_DTYPE=float16

# Embeddings
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
EMBEDDING_DIMENSIONS=1024
EMBEDDING_BATCH_SIZE=16

# Qdrant
QDRANT_COLLECTION=giana_qwen3_1024

# LLM (cloud)
FEATHERLESS_API_KEY=rc_...
FEATHERLESS_MODEL_BASE=Qwen/Qwen2.5-3B-Instruct
AI_ENABLE_THINKING=false         # sin efecto en Qwen2.5; reservado para Nemotron/Gemma4

# TTS
TTS_MODEL=hexgrad/Kokoro-82M
TTS_VOICE=ef_dora                # voz española
TTS_LANGUAGE=e
```

## Uso

```bash
# 1. Cargar documentos en Qdrant (panel visual)
streamlit run start_ingest.py
# O por consola:
python -m ingestion.ingest_to_qdrant

# 2. Iniciar la app de voz
streamlit run app.py
```

## Tests y benchmarks

```bash
python test_gpu.py                 # diagnóstico CUDA
python test_stt_local.py audio.wav  # STT Parakeet
python test_embedding_local.py     # embeddings Qwen3
python test_tts_local.py           # TTS Kokoro (genera test_kokoro.wav)
python test_voice_pipeline.py audio.wav  # pipeline completo
python benchmark_local_ai.py       # benchmark 5 iteraciones
```

## Estructura

```
giana/
├── config.py            # .env + validación
├── gpu_runtime.py       # gestor CUDA (VRAM, cache, OOM)
├── stt_local.py         # Parakeet STT (GPU)
├── embeddings.py        # Qwen3-Embedding (GPU, 1024 dim)
├── qdrant_store.py      # Qdrant local
├── retriever.py         # RAG (embedding + Qdrant)
├── graph.py             # LangGraph (normalize → fixed → retrieve → generate)
├── ai_client_config.py  # Qwen2.5 vía Featherless (streaming SSE)
├── tts_local.py         # Kokoro TTS (GPU)
├── voice_pipeline.py   # orquestador completo con métricas
├── prompts.py          # personalidad de GIANA
├── state.py            # estado del grafo
├── formatting.py       # contexto + prompt
└── guardrails.py       # respuestas fijas

components/
└── microphone_recorder/ # grabador JS (waveform real, auto-stop 10s)

ingestion/
├── load_documents.py
├── extract.py
├── chunk_text.py
└── ingest_to_qdrant.py  # Qwen3-Embedding CUDA → Qdrant 1024
```

## VRAM (RTX 3050 8 GB)

Con `GPU_RESIDENCY_MODE=all` los tres modelos cargados simultáneamente:

| Modelo | VRAM aprox |
| --- | --- |
| Parakeet TDT 0.6B (fp16) | ~1.2 GB |
| Qwen3-Embedding 0.6B (fp16) | ~1.1 GB |
| Kokoro-82M | ~0.6 GB |
| **Total residente** | **~2.9 GB** |

Quedan ~5 GB libres para inferencia. Si se produce OOM, cambiar a
`GPU_RESIDENCY_MODE=sequential` (carga/libera modelos por fase).

## Seguridad

- La API key de Featherless solo vive en `.env` (gitignored). Nunca se loguea.
- Audio, embeddings y documentos son 100% locales.
- Solo se envía a Featherless: pregunta + contexto RAG necesario para el LLM.

## Limitaciones

- Requiere GPU NVIDIA CUDA (no hay fallback silencioso a CPU).
- espeak-ng necesario para fonetización española de Kokoro.
- La primera ejecución descarga los modelos (~2 GB total en caché HF).
- Qdrant debe estar corriendo localmente.
