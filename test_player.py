"""test_player.py · Test aislado del reproductor de audio.

Genera un tono de 60 segundos, lo reproduce con st.audio(autoplay=True)
y añade un botón para provocar reruns durante playback.

El audio NO debe cortarse al pulsar el botón.

Uso:
    streamlit run test_player.py
"""

from __future__ import annotations

import io

import numpy as np
import streamlit as st

st.set_page_config(page_title="Test Audio Player", layout="wide")
st.title("Test Audio Player · 60 segundos")

DURATION = 60.0
SAMPLE_RATE = 24000


@st.cache_data
def generate_tone(duration: float, sample_rate: int) -> bytes:
    """Genera un tono senoidal de 60s a 24kHz."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    # Tono que cambia de frecuencia para distinguir el progreso.
    freq = 220 + 200 * np.sin(2 * np.pi * 0.05 * t)
    wave = 0.3 * np.sin(2 * np.pi * freq * t)
    pcm = (wave * 32767).astype(np.int16)

    import struct

    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(pcm) * 2))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(pcm) * 2))
    buf.write(pcm.tobytes())
    return buf.getvalue()


if "play_count" not in st.session_state:
    st.session_state.play_count = 0

st.write(f"Duración del audio: {DURATION}s")
st.write(f"Botones presionados durante playback: {st.session_state.play_count}")

audio_bytes = generate_tone(DURATION, SAMPLE_RATE)

st.write("### Reproctor (autoplay al montar)")
st.audio(audio_bytes, format="audio/wav", autoplay=True)

st.write("### Controles de prueba")
if st.button("Provocar rerun (no debe cortar el audio)"):
    st.session_state.play_count += 1
    st.rerun()

if st.button("Otro rerun inocuo"):
    st.toast("Rerun provocado")
    st.rerun()

st.caption("Si el audio se corta al pulsar los botones, el player no es estable.")