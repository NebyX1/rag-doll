"""Diagnóstico seguro de Gemma con thinking deshabilitado en Featherless."""

from __future__ import annotations

import json
import sys
import time

import requests

from giana.ai_client_config import (
    _build_chat_url,
    _build_headers,
    _build_payload,
    _parse_stream_event,
)
from giana.config import settings


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    messages = [
        {"role": "system", "content": "Respondé de forma directa, sin explicar razonamiento."},
        {"role": "user", "content": "Respondé solamente: Hola desde GIANA."},
    ]
    payload = _build_payload(messages, stream=True)
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    started = time.perf_counter()
    ttft = None
    content: list[str] = []
    reasoning_chars = 0
    finish_reason = None
    with requests.post(
        _build_chat_url(),
        headers=_build_headers(),
        json=payload,
        timeout=120,
        stream=True,
    ) as response:
        status = response.status_code
        response.raise_for_status()
        for raw in response.iter_lines(decode_unicode=False):
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            event, is_done = _parse_stream_event(line)
            if is_done:
                break
            if event is None:
                continue
            choices = event.get("choices", [])
            if not choices:
                continue
            finish_reason = choices[0].get("finish_reason") or finish_reason
            delta = choices[0].get("delta", {})
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            reasoning_chars += len(reasoning) if isinstance(reasoning, str) else 0
            chunk = delta.get("content") or ""
            if chunk:
                if ttft is None:
                    ttft = time.perf_counter() - started
                content.append(chunk)

    total = time.perf_counter() - started
    answer = "".join(content).strip()
    print(f"model={settings.featherless_model_base}")
    print(f"thinking={payload['chat_template_kwargs']['enable_thinking']}")
    print(f"HTTP status={status}")
    print(f"TTFT={ttft or 0:.3f}s")
    print(f"total={total:.3f}s")
    print(f"content={answer}")
    print(f"reasoning_present={reasoning_chars > 0}")
    print(f"reasoning_chars={reasoning_chars}")
    print(f"finish_reason={finish_reason}")


if __name__ == "__main__":
    main()
