"""test_gpu.py · Diagnóstico CUDA para GIANA.

Uso:
    python test_gpu.py

Verifica que PyTorch detecte la GPU y pueda ejecutar una operación tensorial
mínima sobre CUDA. No carga modelos: solo confirma el entorno.

Resultado final:
    CUDA READY   ->  todo en orden, se puede continuar.
    CUDA FAILED  ->  no hay GPU utilizable.
"""

from __future__ import annotations

import platform
import sys
import time


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _section("GPU / CUDA DIAGNOSTIC · GIANA")
    print(f"Python      : {platform.python_version()} ({platform.architecture()[0]})")
    print(f"Platform    : {platform.platform()}")

    try:
        import torch
    except ImportError:
        print("\nPyTorch NO está instalado. Instalá con el index CUDA:")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu121")
        _section("FINAL")
        print("CUDA FAILED")
        sys.exit(1)

    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA build  : {torch.version.cuda}")
    print(f"cuDNN       : {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'no disponible'}")

    _section("DISPOSITIVO CUDA")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available : {'YES' if cuda_ok else 'NO'}")
    if not cuda_ok:
        print("\nNo se detectó CUDA. Revisá driver NVIDIA e instalación de PyTorch CUDA.")
        print("No se hará fallback silencioso a CPU: la arquitectura GIANA requiere GPU.")
        _section("FINAL")
        print("CUDA FAILED")
        sys.exit(1)

    print(f"Device count   : {torch.cuda.device_count()}")
    print(f"Device 0       : {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    print(f"VRAM total     : {vram_gib:.2f} GiB ({props.total_memory} bytes)")
    print(f"Compute cap.   : {props.major}.{props.minor}")
    print(f"Multi-proc     : {props.multi_processor_count}")

    _section("MEMORIA CUDA")
    torch.cuda.reset_peak_memory_stats()
    alloc = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    print(f"Allocated : {alloc / (1024**2):.2f} MiB")
    print(f"Reserved  : {reserved / (1024**2):.2f} MiB")

    _section("OPERACIÓN TENSORIAL EN GPU")
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)

    # Warmup (la primera kernel launch tiene overhead).
    for _ in range(3):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()

    iters = 20
    started = time.perf_counter()
    for _ in range(iters):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    per_iter_ms = (elapsed / iters) * 1000.0

    flops = 2 * (2048 ** 3) * iters  # 2*N^3 FLOPs por matmul
    tflops = flops / elapsed / 1e12

    print(f"Matmul 2048x2048 fp16 · {iters} iters")
    print(f"Elapsed total : {elapsed:.3f} s")
    print(f"Por iteración : {per_iter_ms:.2f} ms")
    print(f"Throughput    : {tflops:.2f} TFLOP/s (fp16)")

    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
    print(f"Peak alloc    : {peak_alloc:.2f} MiB")
    print(f"Peak reserved : {peak_reserved:.2f} MiB")

    # Limpieza.
    del a, b, c
    torch.cuda.empty_cache()

    _section("FINAL")
    print(f"GPU         : {torch.cuda.get_device_name(0)}")
    print(f"VRAM        : {vram_gib:.2f} GiB")
    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA build  : {torch.version.cuda}")
    print(f"Compute     : {props.major}.{props.minor}")
    print(f"Matmul fp16 : {per_iter_ms:.2f} ms / {tflops:.2f} TFLOP/s")
    print("CUDA READY")


if __name__ == "__main__":
    main()