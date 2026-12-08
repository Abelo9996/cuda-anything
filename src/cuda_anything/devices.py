"""What GPU is here, if any."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Optional

_cached: Optional[dict] = None


def _smi_name() -> Optional[str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    line = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    return line or None


def _apple_chip() -> str:
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "Apple silicon"
    except (OSError, subprocess.SubprocessError):
        return "Apple silicon"


def describe(refresh: bool = False) -> dict:
    """Report the GPU as seen by whichever GPU library is installed.

    `cuda` is an NVIDIA device. `mps` is an Apple GPU reachable through PyTorch.
    """
    global _cached
    if _cached is not None and not refresh:
        return _cached
    info: dict = {"cuda": False, "mps": False, "name": None, "via": None, "libraries": {}}
    try:
        import cupy

        info["libraries"]["cupy"] = cupy.__version__
        try:
            if cupy.cuda.runtime.getDeviceCount() > 0:
                info.update(cuda=True, via="cupy")
        except Exception as error:
            info["libraries"]["cupy"] += f" (no device: {type(error).__name__})"
    except Exception:
        pass
    try:
        import torch

        info["libraries"]["torch"] = torch.__version__
        if torch.cuda.is_available():
            info.update(cuda=True, via=info["via"] or "torch", name=torch.cuda.get_device_name(0))
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            info.update(mps=True, via="torch", name=f"{_apple_chip()} GPU (MPS)")
    except Exception:
        pass
    try:
        import numba
        from numba import cuda as numba_cuda

        info["libraries"]["numba"] = numba.__version__
        if numba_cuda.is_available():
            info.update(cuda=True, via=info["via"] or "numba")
    except Exception:
        pass
    smi = _smi_name()
    if smi:
        if info["cuda"] or not info["name"]:
            info["name"] = smi.split(",")[0].strip()
        info["nvidia_smi"] = smi
    info["platform"] = f"{platform.system()} {platform.machine()}"
    _cached = info
    return info


def has_gpu() -> bool:
    info = describe()
    return bool(info["cuda"] or info["mps"])


def usable() -> bool:
    """True when ports may run: an NVIDIA device, or an Apple GPU through PyTorch.

    CUDA_ANYTHING_FORCE_DEVICE=1 runs ports with no GPU at all and =0 pretends there is none.
    Both are only useful for testing.
    """
    forced = os.environ.get("CUDA_ANYTHING_FORCE_DEVICE")
    if forced == "1":
        return True
    if forced == "0":
        return False
    return has_gpu()
