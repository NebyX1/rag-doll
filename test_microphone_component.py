"""Prueba aislada del grabador de navegador.

Ejecutar con: streamlit run test_microphone_component.py
"""

import streamlit as st

from components.microphone_recorder import microphone_recorder

st.title("Prueba del grabador GIANA")
result = microphone_recorder(max_seconds=10, key="microphone_component_test")
if result:
    st.success(f"Audio recibido: {result.get('duration', 0):.1f} s")
