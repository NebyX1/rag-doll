"""Diagnóstico autónomo y seguro de capacidades TTS en Featherless AI.

Ejecutar: python test_tts.py
"""

from __future__ import annotations

import base64
import binascii
from contextlib import redirect_stderr, redirect_stdout
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote, urlsplit, urlunsplit

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("FEATHERLESS_API_KEY", "").strip()
BASE_URL = os.getenv("FEATHERLESS_BASE_URL", "https://api.featherless.ai/v1").strip().rstrip("/")
MODEL_FROM_ENV = os.getenv("FEATHERLESS_MODEL_TTS", "").strip()
MODEL = MODEL_FROM_ENV or "hexgrad/Kokoro-82M"
MODEL_FALLBACK_USED = not bool(MODEL_FROM_ENV)

METADATA_TIMEOUT = 30
INFERENCE_TIMEOUT = 120
SAFE_HEADER_NAMES = {
    "allow",
    "content-length",
    "content-type",
    "retry-after",
    "server",
    "x-request-id",
}
SENSITIVE_KEYS = {
    "access-token",
    "api-key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
}
AUDIO_FIELD_NAMES = {
    "audio",
    "audio_base64",
    "audio_url",
    "base64",
    "content",
    "data",
    "file",
    "file_url",
    "output",
    "outputs",
    "result",
    "results",
    "url",
}
CAPABILITY_TERMS = (
    "audio",
    "speech",
    "tts",
    "text-to-speech",
    "text_to_speech",
    "audio-generation",
    "audio_generation",
)


def configure_stdout() -> None:
    """Evita mojibake en consolas Windows modernas sin imponer una dependencia."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class TeeStream:
    def __init__(self, console: TextIO, log_file: TextIO) -> None:
        self.console = console
        self.log_file = log_file

    def write(self, text: str) -> int:
        console_written = self.console.write(text)
        self.log_file.write(text)
        return console_written

    def flush(self) -> None:
        self.console.flush()
        self.log_file.flush()


def separator(title: str) -> None:
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def is_sensitive_key(key: object) -> bool:
    normalized = str(key).lower().replace("_", "-")
    return normalized in SENSITIVE_KEYS or normalized.endswith("-token")


def looks_like_base64(value: str) -> bool:
    return len(value) > 256 and bool(re.fullmatch(r"[A-Za-z0-9+/=\s]+", value))


def sanitize_text(value: str) -> str:
    redacted = value
    if API_KEY:
        redacted = redacted.replace(API_KEY, "[REDACTED]")
    redacted = re.sub(r"(?i)(bearer\s+)[^\s,;]+", r"\1[REDACTED]", redacted)
    return redacted


def sanitize(value: Any, key: str | None = None) -> Any:
    """Redacta recursivamente secretos y blobs base64 antes de imprimirlos."""
    if key and is_sensitive_key(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(item_key): sanitize(item_value, str(item_key)) for item_key, item_value in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, str) and looks_like_base64(value):
        return f"[BASE64 OMITTED: {len(value)} chars]"
    if isinstance(value, str):
        return sanitize_text(value)
    return value


def safe_url(url: str) -> str:
    """Oculta credenciales o parámetros potencialmente sensibles de una URL."""
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def json_output(value: Any) -> None:
    print(json.dumps(sanitize(value), indent=2, ensure_ascii=False, default=str))


def request_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return headers


def relevant_headers(response: requests.Response) -> dict[str, str]:
    selected: dict[str, str] = {}
    for name, value in response.headers.items():
        lower_name = name.lower()
        if lower_name in SAFE_HEADER_NAMES or "ratelimit" in lower_name:
            selected[name] = value
    return selected


def classify_exception(exc: requests.RequestException) -> str:
    if isinstance(exc, requests.Timeout):
        return "TIMEOUT"
    if isinstance(exc, requests.ConnectionError):
        if "name or service not known" in str(exc).lower() or "getaddrinfo" in str(exc).lower():
            return "DNS ERROR"
        return "CONNECTION ERROR"
    return "REQUEST ERROR"


def parse_response(response: requests.Response) -> tuple[Any | None, str | None]:
    content_type = response.headers.get("Content-Type", "").lower()
    if "json" not in content_type and not response.content.lstrip().startswith((b"{", b"[")):
        return None, None
    try:
        return response.json(), None
    except ValueError as exc:
        return None, f"JSON PARSE ERROR: {exc}"


def print_response(response: requests.Response, response_data: Any | None, parse_error: str | None) -> None:
    print(f"Status: {response.status_code}")
    print(f"Content-Type: {response.headers.get('Content-Type', 'UNKNOWN')}")
    print(f"Content-Length: {response.headers.get('Content-Length', len(response.content))}")
    print(f"Elapsed: {response.elapsed.total_seconds():.3f} s")
    headers = relevant_headers(response)
    if headers:
        print("Response headers:")
        json_output(headers)
    if response_data is not None:
        print("Response JSON:")
        json_output(response_data)
    elif parse_error:
        print(parse_error)
    elif response.content:
        extension, detected = detect_audio_type(
            response.content, response.headers.get("Content-Type", "")
        )
        if extension:
            print(f"AUDIO RESPONSE: {detected} ({len(response.content)} bytes)")
        elif "application/octet-stream" in response.headers.get("Content-Type", "").lower():
            print("UNKNOWN BINARY RESPONSE")
            print(f"First bytes: {response.content[:16].hex()}")
        else:
            preview = response.content[:500].decode("utf-8", errors="replace")
            print(f"Response body preview: {sanitize(preview)}")
    else:
        print("Response body: <empty>")


def perform_request(
    title: str,
    method: str,
    url: str,
    *,
    timeout: int,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    separator(title)
    print(f"Method: {method}")
    print(f"URL: {safe_url(url)}")
    if payload is not None:
        print("Request JSON:")
        json_output(payload)

    started = time.perf_counter()
    try:
        response = requests.request(
            method,
            url,
            headers=request_headers(),
            json=payload,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        elapsed = time.perf_counter() - started
        category = classify_exception(exc)
        print(f"{category}: {type(exc).__name__}: {sanitize_text(str(exc))}")
        print(f"Elapsed: {elapsed:.3f} s")
        return {"error": f"{category}: {exc}", "response": None, "data": None}

    data, parse_error = parse_response(response)
    print_response(response, data, parse_error)
    return {"response": response, "data": data, "parse_error": parse_error}


def value_or_unknown(value: Any) -> str:
    if value is None:
        return "UNKNOWN"
    if isinstance(value, bool):
        return "YES" if value else "NO"
    if isinstance(value, (list, dict)) and not value:
        return "UNKNOWN"
    return str(value)


def first_present(data: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if name in data:
            return data[name]
    return None


def summarize_model(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    features = data.get("features") if isinstance(data.get("features"), dict) else {}
    input_modalities = first_present(data, ("input_modalities", "modalities"))
    output_modalities = data.get("output_modalities")
    capability_blob = json.dumps(data, ensure_ascii=False).lower()
    audio_declared = any(term in capability_blob for term in CAPABILITY_TERMS)
    tts_declared = any(term in capability_blob for term in ("tts", "text-to-speech", "text_to_speech", "speech"))
    return {
        "MODEL EXISTS": bool(data.get("id") or data.get("name")),
        "MODEL AVAILABLE": data.get("status") == "active",
        "AVAILABLE ON CURRENT PLAN": data.get("available_on_current_plan"),
        "PIPELINE": first_present(data, ("pipeline_tag", "pipeline", "task", "tasks")),
        "INPUT MODALITIES": input_modalities,
        "OUTPUT MODALITIES": output_modalities,
        "AUDIO CAPABILITY": audio_declared or features.get("audio_output"),
        "TTS CAPABILITY": tts_declared,
    }


def print_model_summary(data: Any) -> dict[str, Any]:
    separator("MODEL SUMMARY")
    summary = summarize_model(data)
    if not summary:
        print("MODEL EXISTS: UNKNOWN")
        return summary
    for name, value in summary.items():
        print(f"{name}: {value_or_unknown(value)}")
    return summary


def model_entry(model_list: Any) -> dict[str, Any] | None:
    entries = model_list.get("data", []) if isinstance(model_list, dict) else []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("id") == MODEL:
            return entry
    return None


def report_audio_models(model_list: Any) -> list[str]:
    entries = model_list.get("data", []) if isinstance(model_list, dict) else []
    matches: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        flattened = json.dumps(entry, ensure_ascii=False).lower()
        if any(term in flattened for term in CAPABILITY_TERMS):
            model_id = entry.get("id")
            if isinstance(model_id, str):
                matches.append(model_id)
    return matches


def detect_audio_type(raw: bytes, content_type: str) -> tuple[str | None, str | None]:
    lowered_content_type = content_type.lower()
    if raw.startswith(b"RIFF") and raw[8:12] == b"WAVE":
        return "wav", "WAV"
    if raw.startswith(b"ID3") or raw[:2] == b"\xff\xfb":
        return "mp3", "MP3"
    if raw.startswith(b"OggS"):
        return "ogg", "OGG"
    if raw.startswith(b"fLaC"):
        return "flac", "FLAC"
    if "audio/mpeg" in lowered_content_type:
        return "mp3", "audio/mpeg"
    if "audio/wav" in lowered_content_type or "audio/x-wav" in lowered_content_type:
        return "wav", "audio/wav"
    if "audio/ogg" in lowered_content_type:
        return "ogg", "audio/ogg"
    if "audio/flac" in lowered_content_type:
        return "flac", "audio/flac"
    if "audio/" in lowered_content_type or "application/octet-stream" in lowered_content_type:
        return "bin", "UNKNOWN AUDIO BINARY"
    return None, None


def save_audio(raw: bytes, content_type: str) -> str | None:
    extension, detected = detect_audio_type(raw, content_type)
    if not extension:
        return None
    output_path = PROJECT_ROOT / f"test_tts_output.{extension}"
    output_path.write_bytes(raw)
    print("AUDIO RECEIVED: YES")
    print(f"SIZE: {len(raw)} bytes")
    print(f"CONTENT TYPE: {content_type or 'UNKNOWN'}")
    print(f"DETECTED TYPE: {detected}")
    print(f"OUTPUT FILE: {output_path.name}")
    return output_path.name


def decode_base64_audio(value: str) -> tuple[bytes | None, str | None]:
    candidate = value.strip()
    if candidate.startswith("data:") and "," in candidate:
        candidate = candidate.split(",", 1)[1]
    try:
        return base64.b64decode(candidate, validate=True), None
    except (binascii.Error, ValueError) as exc:
        return None, str(exc)


def inspect_json_audio(value: Any, path: str = "") -> list[tuple[str, str]]:
    """Encuentra URLs o blobs de audio sin imprimir datos binarios."""
    findings: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if str(key).lower() in AUDIO_FIELD_NAMES and isinstance(child, str):
                if looks_like_base64(child) or child.startswith("data:audio/"):
                    decoded, error = decode_base64_audio(child)
                    if decoded:
                        extension, detected = detect_audio_type(decoded, "")
                        print("BASE64 AUDIO DETECTED")
                        print(f"Field: {child_path}")
                        print(f"Length: {len(child)} chars")
                        print(f"First bytes after decode: {decoded[:16].hex()}")
                        print(f"Detected type: {detected or 'UNKNOWN'}")
                        if extension:
                            output_path = PROJECT_ROOT / f"test_tts_output.{extension}"
                            output_path.write_bytes(decoded)
                            print(f"OUTPUT FILE: {output_path.name}")
                            findings.append(("audio", output_path.name))
                    else:
                        findings.append(("base64_error", f"{child_path}: {error}"))
                elif child.startswith(("http://", "https://")):
                    print(f"AUDIO/FILE URL DETECTED in {child_path}: {safe_url(child)}")
                    findings.append(("url", child))
            findings.extend(inspect_json_audio(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(inspect_json_audio(child, f"{path}[{index}]"))
    return findings


def extract_server_message(data: Any, response: requests.Response | None) -> str | None:
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            for name in ("message", "detail", "code"):
                if error.get(name):
                    return str(error[name])[:500]
        for name in ("message", "detail", "error"):
            if isinstance(data.get(name), str):
                return data[name][:500]
    if response is not None and response.content:
        return response.text[:500]
    return None


def endpoint_classification(response: requests.Response | None) -> str:
    if response is None:
        return "UNKNOWN"
    if response.status_code == 200:
        return "ENDPOINT EXISTS AND REQUEST ACCEPTED"
    if response.status_code in {400, 422}:
        return "ENDPOINT EXISTS BUT PAYLOAD MAY BE INVALID"
    if response.status_code in {401, 403}:
        return "ENDPOINT EXISTS OR ROUTED, AUTH/PLAN ISSUE POSSIBLE"
    if response.status_code == 404:
        return "ENDPOINT PROBABLY NOT AVAILABLE"
    if response.status_code == 405:
        return "ENDPOINT EXISTS BUT METHOD INVALID"
    if response.status_code >= 500:
        return "SERVER-SIDE FAILURE / POSSIBLE ENDPOINT"
    return "UNKNOWN"


def tts_variants(primary: dict[str, Any], endpoint: str) -> list[dict[str, Any]]:
    response = primary.get("response")
    if response is None or response.status_code not in {400, 415, 422}:
        return []
    data = primary.get("data")
    message = (extract_server_message(data, response) or "").lower()
    variants: list[dict[str, Any]] = []
    if "text" in message and ("required" in message or "missing" in message):
        variants.append(
            {
                "why": "La API indicó que falta el campo 'text'.",
                "payload": {"model": MODEL, "text": "Hola, soy GIANA. Esta es una prueba de voz."},
            }
        )
    if "speaker" in message and ("required" in message or "missing" in message):
        variants.append(
            {
                "why": "La API indicó que falta el campo 'speaker'.",
                "payload": {
                    "model": MODEL,
                    "input": "Hola, soy GIANA. Esta es una prueba de voz.",
                    "speaker": "Serena",
                },
            }
        )

    results: list[dict[str, Any]] = []
    for index, variant in enumerate(variants[:2], start=1):
        print(f"\nWHY THIS VARIANT IS BEING TESTED: {variant['why']}")
        results.append(
            perform_request(
                f"TEST 4.{index} - TTS PAYLOAD VARIANT",
                "POST",
                endpoint,
                timeout=INFERENCE_TIMEOUT,
                payload=variant["payload"],
            )
        )
    return results


def main() -> None:
    configure_stdout()
    separator("GIANA / FEATHERLESS TTS DIAGNOSTIC")
    print(f"Fecha: {time.strftime('%Y-%m-%d %H:%M:%S %z')}")
    print(f"Python: {platform.python_version()} ({platform.platform()})")
    print(f"Base URL: {safe_url(BASE_URL)}")
    print(f"TTS Model: {MODEL}")
    print(f"API key configured: {'YES' if API_KEY else 'NO'}")
    if MODEL_FALLBACK_USED:
        print("TTS model source: diagnostic fallback (FEATHERLESS_MODEL_TTS is not configured)")
    else:
        print("TTS model source: FEATHERLESS_MODEL_TTS")

    model_url = f"{BASE_URL}/models/{quote(MODEL, safe='/')}"
    metadata = perform_request("TEST 1 - MODEL METADATA", "GET", model_url, timeout=METADATA_TIMEOUT)
    if metadata["response"] is not None and metadata["response"].status_code == 404 and "/" in MODEL:
        encoded_model_url = f"{BASE_URL}/models/{quote(MODEL, safe='')}"
        metadata = perform_request(
            "TEST 1B - MODEL METADATA (URL-ENCODED ID)",
            "GET",
            encoded_model_url,
            timeout=METADATA_TIMEOUT,
        )
    model_summary = print_model_summary(metadata["data"])

    general_models = perform_request(
        "TEST 2A - GENERAL MODEL LIST",
        "GET",
        f"{BASE_URL}/models?per_page=100",
        timeout=METADATA_TIMEOUT,
    )
    separator("TEST 2A - MATCHING MODEL ENTRY")
    entry = model_entry(general_models["data"])
    if entry:
        json_output(entry)
    else:
        print(f"{MODEL} was not present in this page of the general listing.")

    audio_models = perform_request(
        "TEST 2B - AUDIO MODEL LIST",
        "GET",
        f"{BASE_URL}/models?modalities=audio&per_page=100",
        timeout=METADATA_TIMEOUT,
    )
    matches = report_audio_models(audio_models["data"])
    separator("TEST 2B - AUDIO/TTS MODEL REPORT")
    print(f"Models with audio/speech/TTS-related metadata: {len(matches)}")
    for model_id in matches:
        print(f"- {model_id}")

    perform_request("PLAN METADATA", "GET", f"{BASE_URL}/plan", timeout=METADATA_TIMEOUT)

    audio_endpoint = f"{BASE_URL}/audio/speech"
    primary_tts = perform_request(
        "TEST 3 - OPENAI-STYLE TTS ENDPOINT",
        "POST",
        audio_endpoint,
        timeout=INFERENCE_TIMEOUT,
        payload={
            "model": MODEL,
            "input": "Hola, soy GIANA. Ahora sí puedo hablar.",
            "voice": "Serena",
        },
    )
    print(f"Endpoint classification: {endpoint_classification(primary_tts['response'])}")
    audio_received = False
    output_file: str | None = None
    if primary_tts["response"] is not None:
        response = primary_tts["response"]
        output_file = save_audio(response.content, response.headers.get("Content-Type", ""))
        audio_received = output_file is not None
        if primary_tts["data"] is not None:
            findings = inspect_json_audio(primary_tts["data"])
            for finding_type, finding_value in findings:
                if finding_type == "audio":
                    audio_received = True
                    output_file = finding_value

    variants = tts_variants(primary_tts, audio_endpoint)
    for variant in variants:
        response = variant.get("response")
        if response is None:
            continue
        candidate_file = save_audio(response.content, response.headers.get("Content-Type", ""))
        if candidate_file:
            audio_received = True
            output_file = candidate_file
        if variant.get("data") is not None:
            for finding_type, finding_value in inspect_json_audio(variant["data"]):
                if finding_type == "audio":
                    audio_received = True
                    output_file = finding_value

    chat = perform_request(
        "TEST 5 - CHAT COMPLETIONS WITH TTS MODEL",
        "POST",
        f"{BASE_URL}/chat/completions",
        timeout=INFERENCE_TIMEOUT,
        payload={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hola, soy GIANA. Esta es una prueba de voz."}],
        },
    )
    completion = perform_request(
        "TEST 6 - COMPLETIONS WITH TTS MODEL",
        "POST",
        f"{BASE_URL}/completions",
        timeout=INFERENCE_TIMEOUT,
        payload={"model": MODEL, "prompt": "Hola, soy GIANA. Esta es una prueba de voz."},
    )

    for path in ("audio/speech", "audio", "speech", "tts"):
        perform_request(
            f"TEST 7 - OPTIONS /{path}",
            "OPTIONS",
            f"{BASE_URL}/{path}",
            timeout=METADATA_TIMEOUT,
        )

    messages = [
        extract_server_message(primary_tts["data"], primary_tts["response"]),
        extract_server_message(chat["data"], chat["response"]),
        extract_server_message(completion["data"], completion["response"]),
    ]
    most_important_message = next((message for message in messages if message), "UNKNOWN")
    audio_endpoint_state = endpoint_classification(primary_tts["response"])
    tts_accepted = primary_tts["response"] is not None and primary_tts["response"].status_code == 200

    separator("FINAL DIAGNOSIS")
    print(f"MODEL EXISTS: {value_or_unknown(model_summary.get('MODEL EXISTS'))}")
    print(
        "MODEL AVAILABLE ON PLAN: "
        f"{value_or_unknown(model_summary.get('AVAILABLE ON CURRENT PLAN'))}"
    )
    print(f"MODEL DECLARES AUDIO: {value_or_unknown(model_summary.get('AUDIO CAPABILITY'))}")
    print(f"MODEL DECLARES TTS: {value_or_unknown(model_summary.get('TTS CAPABILITY'))}")
    print(f"/audio/speech EXISTS: {audio_endpoint_state}")
    print(f"TTS REQUEST ACCEPTED: {'YES' if tts_accepted else 'NO'}")
    print(f"AUDIO RECEIVED: {'YES' if audio_received else 'NO'}")
    print(f"OUTPUT FILE: {output_file or 'NONE'}")
    print(f"MOST IMPORTANT SERVER MESSAGE: {sanitize(most_important_message)}")
    if audio_received:
        conclusion = "The API returned audio bytes or JSON-embedded audio for the tested request."
    elif audio_endpoint_state == "ENDPOINT EXISTS BUT PAYLOAD MAY BE INVALID":
        conclusion = "The audio route appears to exist, but the API rejected this payload. Inspect its error message."
    elif audio_endpoint_state == "ENDPOINT PROBABLY NOT AVAILABLE":
        conclusion = "The tested OpenAI-style audio route is probably not exposed by this API."
    else:
        conclusion = "No conclusion beyond the recorded HTTP responses can be made."
    print(f"LIKELY CONCLUSION: {conclusion}")


if __name__ == "__main__":
    configure_stdout()
    log_path = PROJECT_ROOT / "Respuesta_Logs.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        with redirect_stdout(TeeStream(sys.stdout, log_file)), redirect_stderr(
            TeeStream(sys.stderr, log_file)
        ):
            main()
