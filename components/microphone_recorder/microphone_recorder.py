"""Componente Streamlit para grabar WAV mono 16 kHz en el navegador."""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component(
    "giana_microphone_recorder_v3",
    path=str((Path(__file__).resolve().parent / "frontend").resolve()),
)


def microphone_recorder(max_seconds: int, key: str) -> dict | None:
    """Renderiza el grabador y devuelve audio_base64, RMS y duración."""
    return _component(max_seconds=max_seconds, key=key, default=None)
