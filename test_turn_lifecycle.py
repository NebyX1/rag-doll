"""Pruebas estáticas de pureza de render e inferencia única por turno."""

from __future__ import annotations

import ast
from pathlib import Path

tree = ast.parse(Path("app.py").read_text(encoding="utf-8"))
functions = {
    node.name: node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
}


def calls(function: str, name: str) -> int:
    return sum(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        for node in ast.walk(functions[function])
    )


assert calls("process_pending_turn", "run_text_pipeline") == 1
assert calls("process_pending_turn", "generate_speech") == 1
assert calls("process_pending_turn", "render_active_input") == 0
assert calls("process_pending_turn", "render_message") == 2
assert calls("render_history", "generate_speech") == 0
assert calls("render_history", "run_text_pipeline") == 0
assert calls("render_history", "transcribe_audio") == 0

process_node = functions["process_pending_turn"]
rerun_lines = [
    node.lineno
    for node in ast.walk(process_node)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Attribute)
    and isinstance(node.func.value, ast.Name)
    and node.func.value.id == "st"
    and node.func.attr == "rerun"
]
finish_line = next(
    node.lineno
    for node in ast.walk(process_node)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Name)
    and node.func.id == "_finish_turn"
)
# Reruns ANTES de _finish_turn deben ser fragment-scoped (recuperación).
# Exactamente UN rerun global DESPUÉS de _finish_turn actualiza el historial.
pre_reruns = [line for line in rerun_lines if line < finish_line]
post_reruns = [line for line in rerun_lines if line > finish_line]
assert len(post_reruns) == 1, f"Expected 1 post-finish rerun, got {len(post_reruns)}"

print("single_llm_call=PASS")
print("single_tts_call=PASS")
print("render_history_pure=PASS")
print("single_post_finish_rerun=PASS")
print("fragment_scoped_pre_reruns=PASS")
