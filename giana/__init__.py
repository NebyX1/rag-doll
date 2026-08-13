"""Paquete principal de GIANA.

Importar `giana` NO carga el grafo por defecto: los submódulos se importan
explícitamente cuando hacen falta. Así `giana.config`, `giana.gpu_runtime`,
`giana.stt_local`, etc. pueden usarse sin arrastrar langgraph ni el LLM.
"""

__all__ = []