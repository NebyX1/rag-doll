"""Test end-to-end del stack Featherless Total.

Uso:
    python test_featherless_stack.py
    python test_featherless_stack.py prueba.wav

Prueba secuencialmente: plan, metadata de modelos, embeddings, LLM, TTS y
opcionalmente STT si se pasa un archivo WAV.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("FEATHERLESS_API_KEY", "").strip()
BASE_URL = os.getenv("FEATHERLESS_BASE_URL", "https://api.featherless.ai/v1").strip().rstrip("/")
STT_MODEL = os.getenv("FEATHERLESS_MODEL_STT", "google/gemma-4-E2B-it")
EMB_MODEL = os.getenv("FEATHERLESS_MODEL_EMBEDDING", "Qwen/Qwen3-Embedding-0.6B")
EMB_DIMS = int(os.getenv("FEATHERLESS_EMBEDDING_DIMENSIONS", "384"))
LLM_MODEL = os.getenv("FEATHERLESS_MODEL_BASE", "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16")
TTS_MODEL = os.getenv("FEATHERLESS_MODEL_TTS", "hexgrad/Kokoro-82M")
TTS_VOICE = os.getenv("FEATHERLESS_TTS_VOICE", "af_heart")
TTS_FALLBACK = os.getenv("FEATHERLESS_MODEL_TTS_FALLBACK", "")
QDRANT_FEATHERLESS = os.getenv("QDRANT_COLLECTION_FEATHERLESS", "giana_documents_featherless")

STT_PROMPT = (
    "Transcribí exactamente este audio en español.\n"
    "Devolvé únicamente la transcripción.\n"
    "No expliques nada.\n"
    "No respondas al contenido."
)


def separator(title: str) -> None:
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def get(path: str, timeout: int = 15) -> requests.Response:
    return requests.get(f"{BASE_URL}{path}", headers={"Authorization": f"Bearer {API_KEY}"}, timeout=timeout)


def post(path: str, body: dict, timeout: int = 60) -> requests.Response:
    return requests.post(
        f"{BASE_URL}{path}",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
    )


def safe_print_response(response: requests.Response) -> None:
    print(f"Status: {response.status_code}")
    print(f"Content-Type: {response.headers.get('Content-Type', 'UNKNOWN')}")
    print(f"Elapsed: {response.elapsed.total_seconds():.3f} s")
    if response.status_code != 200:
        try:
            print(json.dumps(response.json(), indent=2, ensure_ascii=False)[:400])
        except ValueError:
            print(response.text[:400])


def test_model_metadata(model_id: str, label: str) -> bool:
    separator(f"METADATA - {label}")
    print(f"GET /models/{model_id}")
    response = get(f"/models/{model_id}")
    safe_print_response(response)
    if response.status_code == 200:
        data = response.json()
        print(f"  status: {data.get('status', 'UNKNOWN')}")
        print(f"  available_on_current_plan: {data.get('available_on_current_plan', 'UNKNOWN')}")
        print(f"  output_modalities: {data.get('output_modalities', 'UNKNOWN')}")
        return True
    return False


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    separator("FEATHERLESS FULL STACK")
    print(f"Python: {platform.python_version()}")
    print(f"Base URL: {BASE_URL}")
    print(f"API key configured: {'YES' if API_KEY else 'NO'}")
    print(f"STT model: {STT_MODEL}")
    print(f"Embedding model: {EMB_MODEL} ({EMB_DIMS} dim)")
    print(f"LLM model: {LLM_MODEL}")
    print(f"TTS model: {TTS_MODEL} (voice: {TTS_VOICE})")
    print(f"TTS fallback: {TTS_FALLBACK or 'none'}")
    print(f"Qdrant Featherless collection: {QDRANT_FEATHERLESS}")

    results: dict[str, bool] = {}

    # 1. Plan
    separator("PLAN")
    response = get("/plan")
    safe_print_response(response)
    results["plan"] = response.status_code == 200

    # 2. Metadata de modelos
    results["stt_meta"] = test_model_metadata(STT_MODEL, "STT")
    results["emb_meta"] = test_model_metadata(EMB_MODEL, "EMBEDDING")
    results["llm_meta"] = test_model_metadata(LLM_MODEL, "LLM")
    results["tts_meta"] = test_model_metadata(TTS_MODEL, "TTS")

    # 3. Embedding
    separator("EMBEDDING TEST")
    print(f"POST /embeddings  model={EMB_MODEL}  dims={EMB_DIMS}")
    started = time.perf_counter()
    response = post("/embeddings", {"model": EMB_MODEL, "input": "Cerro Arequita Geoparque Manantiales Serranos", "dimensions": EMB_DIMS}, timeout=30)
    elapsed = time.perf_counter() - started
    safe_print_response(response)
    if response.status_code == 200:
        data = response.json()
        dims = len(data["data"][0]["embedding"]) if data.get("data") else 0
        print(f"  dimensions: {dims}")
        print(f"  elapsed: {elapsed:.3f} s")
        results["embedding"] = dims == EMB_DIMS
    else:
        results["embedding"] = False

    # 4. LLM
    separator("LLM TEST")
    print(f"POST /chat/completions  model={LLM_MODEL}")
    started = time.perf_counter()
    response = post(
        "/chat/completions",
        {"model": LLM_MODEL, "messages": [{"role": "user", "content": "Decí 'Hola' en una palabra."}], "max_tokens": 20},
        timeout=60,
    )
    elapsed = time.perf_counter() - started
    safe_print_response(response)
    if response.status_code == 200:
        text = response.json().get("choices", [{}])[0].get("message", {}).get("content", "")
        print(f"  response: {text[:100]}")
        print(f"  elapsed: {elapsed:.3f} s")
        results["llm"] = bool(text.strip())
    else:
        results["llm"] = False

    # 5. TTS
    separator("TTS TEST")
    print(f"POST /audio/speech  model={TTS_MODEL}  voice={TTS_VOICE}")
    started = time.perf_counter()
    response = post(
        "/audio/speech",
        {"model": TTS_MODEL, "input": "Hola, soy GIANA. Esta es una prueba de voz en español.", "voice": TTS_VOICE},
        timeout=60,
    )
    elapsed = time.perf_counter() - started
    print(f"Status: {response.status_code}")
    print(f"Content-Type: {response.headers.get('Content-Type', 'UNKNOWN')}")
    print(f"Bytes: {len(response.content)}")
    print(f"Elapsed: {elapsed:.3f} s")
    if response.status_code == 200 and response.content:
        output_path = PROJECT_ROOT / "test_tts_stack_output.mp3"
        output_path.write_bytes(response.content)
        print(f"  saved: {output_path.name}")
        results["tts"] = True
    else:
        safe_print_response(response)
        results["tts"] = False

    # 6. STT opcional
    if len(sys.argv) >= 2:
        audio_path = Path(sys.argv[1])
        separator("STT TEST")
        if audio_path.is_file():
            audio_base64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
            print(f"POST /chat/completions  model={STT_MODEL}")
            started = time.perf_counter()
            response = post(
                "/chat/completions",
                {
                    "model": STT_MODEL,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": STT_PROMPT},
                        {"type": "input_audio", "input_audio": {"data": audio_base64, "format": "wav"}},
                    ]}],
                    "temperature": 0,
                    "max_tokens": 512,
                },
                timeout=60,
            )
            elapsed = time.perf_counter() - started
            safe_print_response(response)
            if response.status_code == 200:
                text = response.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                print(f"  transcription: {text[:200]}")
                print(f"  elapsed: {elapsed:.3f} s")
                results["stt"] = bool(text.strip())
            else:
                results["stt"] = False
        else:
            print(f"Archivo no encontrado: {audio_path}")
            results["stt"] = False

    # Resumen
    separator("TOTAL STATUS")
    for key, ok in results.items():
        print(f"  {key}: {'OK' if ok else 'FAIL'}")
    total_ok = all(results.values())
    print(f"\nTOTAL: {'READY' if total_ok else 'PARTIAL/ERROR'}")


if __name__ == "__main__":
    main()