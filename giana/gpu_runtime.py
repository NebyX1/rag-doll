"""gpu_runtime.py · Gestor central de CUDA para GIANA.

Responsabilidades:
- Detectar CUDA al arrancar (sin fallback silencioso a CPU si se exige).
- Reportar VRAM y device.
- Cachear modelos GPU (STT, Embeddings, TTS) cargados una sola vez.
- Medir memoria antes/después de cada carga.
- Manejar OOM y liberar memoria solo cuando sea necesario.

No llama a `torch.cuda.empty_cache()` constantemente: solo tras descargar un
modelo o recuperar un OOM.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import lru_cache

import torch

from giana.config import settings

logger = logging.getLogger(__name__)


class CUDANotAvailableError(RuntimeError):
    """Se lanza cuando se requiere CUDA y no está disponible."""


@dataclass(frozen=True)
class GPUInfo:
    available: bool
    device_name: str
    vram_total_bytes: int
    compute_capability: tuple[int, int]
    torch_version: str
    cuda_build: str | None
    multi_processor_count: int


def get_gpu_info() -> GPUInfo:
    """Devuelve información de la GPU. Nunca lanza (devuelve available=False)."""
    available = torch.cuda.is_available()
    if not available:
        return GPUInfo(
            available=False,
            device_name="",
            vram_total_bytes=0,
            compute_capability=(0, 0),
            torch_version=torch.__version__,
            cuda_build=torch.version.cuda,
            multi_processor_count=0,
        )
    idx = settings.local_ai_gpu_index
    props = torch.cuda.get_device_properties(idx)
    return GPUInfo(
        available=True,
        device_name=torch.cuda.get_device_name(idx),
        vram_total_bytes=int(props.total_memory),
        compute_capability=(int(props.major), int(props.minor)),
        torch_version=torch.__version__,
        cuda_build=str(torch.version.cuda),
        multi_processor_count=int(props.multi_processor_count),
    )


def require_cuda() -> GPUInfo:
    """Comprueba CUDA. Si se exige y no está, lanza error claro (no hace fallback a CPU)."""
    info = get_gpu_info()
    if info.available:
        logger.info(
            "[GPU] CUDA available: YES | %s | %.2f GiB | cap %s.%s",
            info.device_name,
            info.vram_total_bytes / (1024 ** 3),
            info.compute_capability[0],
            info.compute_capability[1],
        )
        return info

    if settings.local_ai_require_cuda:
        raise CUDANotAvailableError(
            "CUDA no está disponible. Revisá la instalación de PyTorch/NVIDIA."
        )
    logger.warning("[GPU] CUDA no disponible. LOCAL_AI_REQUIRE_CUDA=false -> se permite CPU.")
    return info


def get_device() -> torch.device:
    """Devuelve el torch.device de trabajo (cuda si hay, cpu si se permite fallback)."""
    info = get_gpu_info()
    if info.available:
        idx = settings.local_ai_gpu_index
        return torch.device(f"cuda:{idx}")
    if settings.local_ai_require_cuda:
        raise CUDANotAvailableError("CUDA no está disponible y se requiere.")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def _device_cached() -> torch.device:
    return get_device()


def device() -> torch.device:
    """Device cacheado para reutilizar en toda la app."""
    return _device_cached()


def get_vram_usage() -> dict[str, float]:
    """Memoria GPU actual en MiB."""
    if not torch.cuda.is_available():
        return {"allocated_mib": 0.0, "reserved_mib": 0.0, "free_mib": 0.0, "total_mib": 0.0}
    idx = settings.local_ai_gpu_index
    alloc = torch.cuda.memory_allocated(idx)
    reserved = torch.cuda.memory_reserved(idx)
    total = torch.cuda.get_device_properties(idx).total_memory
    free = max(0, total - reserved)
    return {
        "allocated_mib": alloc / (1024 ** 2),
        "reserved_mib": reserved / (1024 ** 2),
        "free_mib": free / (1024 ** 2),
        "total_mib": total / (1024 ** 2),
    }


def log_vram(label: str) -> dict[str, float]:
    """Registra VRAM con una etiqueta y devuelve el snapshot."""
    usage = get_vram_usage()
    logger.info(
        "[GPU] %s | allocated=%.1f MiB | reserved=%.1f MiB | free=%.1f MiB",
        label,
        usage["allocated_mib"],
        usage["reserved_mib"],
        usage["free_mib"],
    )
    return usage


def clear_cuda_cache() -> None:
    """Libera caché de CUDA. USAR CON DISCRECIÓN: solo tras OOM o descarga."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("[GPU] Caché de CUDA liberada.")


@dataclass
class LoadResult:
    """Resultado de cargar un modelo GPU con métricas."""
    model: object
    elapsed: float
    vram_after_mib: float
    peak_allocated_mib: float


def load_with_metrics(loader, label: str) -> LoadResult:
    """Ejecuta un loader de modelo, mide tiempo y VRAM, y registra el snapshot."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    log_vram(f"before {label}")
    started = time.perf_counter()
    model = loader()
    elapsed = time.perf_counter() - started
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    peak_alloc = 0.0
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    snapshot = log_vram(f"after {label}")
    logger.info("[GPU] %s loaded in %.2fs | peak alloc %.1f MiB", label, elapsed, peak_alloc)
    return LoadResult(model=model, elapsed=elapsed, vram_after_mib=snapshot["allocated_mib"], peak_allocated_mib=peak_alloc)


def handle_oom(label: str, exc: RuntimeError) -> None:
    """Maneja un OOM: registra allocated/reserved/free y sugiere modo sequential."""
    usage = get_vram_usage()
    logger.error(
        "[GPU] OOM durante %s | allocated=%.1f MiB | reserved=%.1f MiB | free=%.1f MiB",
        label,
        usage["allocated_mib"],
        usage["reserved_mib"],
        usage["free_mib"],
    )
    if settings.gpu_residency_mode != "sequential":
        logger.error(
            "[GPU] Sugerencia: cambiar GPU_RESIDENCY_MODE=sequential para liberar modelos entre fases."
        )
    clear_cuda_cache()
    raise exc


def warmup_tensor() -> None:
    """Operación GPU mínima para forzar inicialización del contexto CUDA."""
    if not torch.cuda.is_available():
        return
    dev = device()
    x = torch.randn(8, 8, device=dev, dtype=torch.float16)
    _ = x @ x
    torch.cuda.synchronize()
    del x