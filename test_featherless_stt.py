"""Diagnóstico autónomo de STT (Speech-to-Text) con Featherless AI.

Uso:
    python test_featherless_stt.py prueba.wav

Convierte el audio a base64 y lo envía a Gemma 4 E2B mediante Chat Completions
multimodal. Muestra el resultado sin exonerar secretos.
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
MODEL = os.getenv("FEATHERLESS_MODEL_STT", "google/gemma-4-E2B-it").strip()
TIMEOUT = int(os.getenv("FEATHERLESS_STT_TIMEOUT_SECONDS", "60"))

STT_PROMPT = (
    "Transcribí exactamente este audio en español.\n"
    "Devolvé únicamente la transcripción.\n"
    "No expliques nada.\n"
    "No respondas al contenido."
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 60)
    print(" FEATHERLESS STT DIAGNOSTIC")
    print("=" * 60)
    print(f"Python: {platform.python_version()}")
    print(f"Base URL: {BASE_URL}")
    print(f"Model: {MODEL}")
    print(f"API key configured: {'YES' if API_KEY else 'NO'}")

    if len(sys.argv) < 2:
        print("\nUso: python test_featherless_stt.py <archivo.wav>")
        print("Proporciona un archivo WAV de audio para transcribir.")
        sys.exit(1)

    audio_path = Path(sys.argv[1])
    if not audio_path.is_file():
        print(f"\nArchivo no encontrado: {audio_path}")
        sys.exit(1)

    print(f"Audio: {audio_path.name} ({audio_path.stat().st_size} bytes)")

    audio_bytes = audio_path.read_bytes()
    audio_base64 = base64.b64encode(audio_bytes).decode("ascii")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": STT_PROMPT},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_base64, "format": "wav"},
                    },
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 512,
    }

    print("\n" + "=" * 60)
    print(" TEST 1 - STT REQUEST")
    print("=" * 60)
    print(f"POST {BASE_URL}/chat/completions")
    print(f"Timeout: {TIMEOUT}s")

    try:
        started = time.perf_counter()
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            json=payload,
            timeout=TIMEOUT,
        )
        elapsed = time.perf_counter() - started
    except requests.RequestException as exc:
        print(f"REQUEST ERROR: {type(exc).__name__}: {exc}")
        sys.exit(1)

    print(f"Status: {response.status_code}")
    print(f"Content-Type: {response.headers.get('Content-Type', 'UNKNOWN')}")
    print(f"Elapsed: {elapsed:.3f} s")

    if response.status_code != 200:
        print("\nError response:")
        try:
            print(json.dumps(response.json(), indent=2, ensure_ascii=False)[:500])
        except ValueError:
            print(response.text[:500])
        sys.exit(1)

    try:
        data = response.json()
    except ValueError:
        print("JSON PARSE ERROR")
        sys.exit(1)

    choices = data.get("choices", [])
    if not choices:
        print("No se devolvieron choices.")
        sys.exit(1)

    message = choices[0].get("message", {})
    text = message.get("content", "").strip()

    print("\n" + "=" * 60)
    print(" TRANSCRIPTION")
    print("=" * 60)
    print(text if text else "<empty>")
    print(f"\nElapsed: {elapsed:.3f} s")
    print(f"Model: {MODEL}")

    print("\n" + "=" * 60)
    print(" FINAL DIAGNOSIS")
    print("=" * 60)
    print(f"STT REQUEST ACCEPTED: {'YES' if text else 'NO'}")
    print(f"TRANSCRIPTION LENGTH: {len(text)} chars")
    print(f"LIKELY CONCLUSION: {'STT funcionando correctamente.' if text else 'No se obtuvo transcripción.'}")


if __name__ == "__main__":
    main()