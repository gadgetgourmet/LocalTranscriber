"""CUDA DLL path registration and GPU discovery for CTranslate2 / faster-whisper on Windows."""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

# Keep DLL directory handles alive for the lifetime of the process so Windows does not unload them.
_DLL_HANDLES: list[Any] = []
_CONFIGURED_DIRS: list[Path] = []
_IS_CONFIGURED = False


def _candidate_nvidia_bin_dirs() -> list[Path]:
    """Locate nvidia/cublas/bin and nvidia/cudnn/bin across active Python site-packages and CUDA_PATH."""
    candidates: list[Path] = []

    # 1. Inspect installed `nvidia` namespace package locations.
    spec = importlib.util.find_spec("nvidia")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            nv_root = Path(loc)
            for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
                bin_dir = nv_root / sub / "bin"
                if bin_dir.is_dir():
                    candidates.append(bin_dir)

    # 2. Check frozen PyInstaller bundle directories (_MEIPASS / _internal).
    if getattr(sys, "frozen", False):
        frozen_roots = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            frozen_roots.append(Path(meipass))
        exe_dir = Path(sys.executable).resolve().parent
        frozen_roots.extend([exe_dir, exe_dir / "_internal"])
        for root in frozen_roots:
            if root.is_dir():
                candidates.append(root)
                nv_root = root / "nvidia"
                if nv_root.is_dir():
                    for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
                        bin_dir = nv_root / sub / "bin"
                        if bin_dir.is_dir():
                            candidates.append(bin_dir)

    # 3. Check standard sys.prefix / site-packages locations as a fallback.
    site_roots = [
        Path(sys.prefix) / "Lib" / "site-packages",
        Path(sys.base_prefix) / "Lib" / "site-packages",
    ]
    for p in sys.path:
        if p:
            site_roots.append(Path(p))

    for root in site_roots:
        nv_root = root / "nvidia"
        if nv_root.is_dir():
            for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
                bin_dir = nv_root / sub / "bin"
                if bin_dir.is_dir():
                    candidates.append(bin_dir)

    # 3. Check system CUDA toolkit path if installed.
    for env_key in ("CUDA_PATH", "CUDA_PATH_V12_6", "CUDA_PATH_V12_4", "CUDA_PATH_V12_0"):
        cuda_path = os.environ.get(env_key)
        if cuda_path:
            bin_dir = Path(cuda_path) / "bin"
            if bin_dir.is_dir():
                candidates.append(bin_dir)

    # Deduplicate while preserving priority order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for d in candidates:
        resolved = d.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def configure_cuda_dlls() -> list[Path]:
    """Register CUDA/cuBLAS/cuDNN DLL directories before importing ctranslate2 or faster_whisper.

    Idempotent and safe to call multiple times.
    """
    global _IS_CONFIGURED
    if _IS_CONFIGURED:
        return list(_CONFIGURED_DIRS)

    dirs = _candidate_nvidia_bin_dirs()
    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    new_path_prefixes: list[str] = []

    for d in dirs:
        d_str = str(d)
        if hasattr(os, "add_dll_directory"):
            try:
                handle = os.add_dll_directory(d_str)
                _DLL_HANDLES.append(handle)
            except OSError:
                pass
        if d_str not in path_parts and d_str not in new_path_prefixes:
            new_path_prefixes.append(d_str)
        _CONFIGURED_DIRS.append(d)

    if new_path_prefixes:
        os.environ["PATH"] = os.pathsep.join(new_path_prefixes + path_parts)

    _IS_CONFIGURED = True
    return list(_CONFIGURED_DIRS)


def _query_nvidia_smi() -> tuple[str, int | None]:
    """Query primary GPU name and total VRAM in MiB via nvidia-smi."""
    try:
        startupinfo = None
        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            startupinfo=startupinfo,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            name = parts[0] if parts else "NVIDIA GPU"
            vram = int(float(parts[1])) if len(parts) > 1 and parts[1].isdigit() else None
            return name, vram
    except Exception:
        pass
    return "", None


def is_apple_silicon() -> bool:
    """Return True when running on macOS Apple Silicon (arm64)."""
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _query_macos_apple_silicon() -> tuple[str, int | None]:
    """Query Apple Silicon chip name and unified memory size in MiB via sysctl."""
    chip = "Apple Silicon"
    mem_mb: int | None = None
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            chip = proc.stdout.strip()
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            mem_mb = int(proc.stdout.strip()) // (1024 * 1024)
    except Exception:
        pass
    return chip, mem_mb


def get_gpu_info() -> dict[str, Any]:
    """Return accelerator availability (CUDA on Windows, MLX Metal on Apple Silicon)."""
    if sys.platform == "darwin":
        chip_name, mem_mb = _query_macos_apple_silicon()
        mlx_available = False
        mlx_error = ""
        if is_apple_silicon():
            try:
                import mlx.core as mx

                mlx_available = bool(mx.metal.is_available())
            except Exception as exc:
                mlx_error = str(exc)
        return {
            "backend": "mlx" if mlx_available else "cpu",
            "cuda_available": False,
            "mlx_available": mlx_available,
            "gpu_available": mlx_available,
            "device_count": 1 if mlx_available else 0,
            "gpu_name": chip_name if mlx_available else f"{chip_name} (CPU)",
            "vram_mb": mem_mb,
            "dll_dirs": [],
            "error": mlx_error,
        }

    dll_dirs = configure_cuda_dlls()
    device_count = 0
    cuda_error = ""

    try:
        import ctranslate2

        device_count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        cuda_error = str(exc)

    gpu_name, vram_mb = _query_nvidia_smi()
    if device_count > 0 and not gpu_name:
        gpu_name = "NVIDIA CUDA GPU"

    return {
        "backend": "cuda" if device_count > 0 else "cpu",
        "cuda_available": device_count > 0,
        "mlx_available": False,
        "gpu_available": device_count > 0,
        "device_count": device_count,
        "gpu_name": gpu_name or ("CPU only" if device_count == 0 else "NVIDIA GPU"),
        "vram_mb": vram_mb,
        "dll_dirs": [str(d) for d in dll_dirs],
        "error": cuda_error,
    }
