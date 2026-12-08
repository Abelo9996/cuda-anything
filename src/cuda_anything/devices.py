"""What GPU is here, if any.

This module never imports a GPU library into the current process. An earlier
version imported every installed one to look for a device. That cost about two
seconds at startup, and on a Windows machine with both CuPy and PyTorch
installed a verify run then ended with an access violation (the exact cause was
not isolated). NVIDIA devices are now found through `nvidia-smi`, installed
libraries through package metadata, and the Apple GPU through a separate PyTorch process when a command requests
a device report. Application dispatch uses a cheap OS compatibility check.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from typing import Optional

_cached: Optional[dict] = None

_PACKAGES = {
    "cupy": ("cupy", "cupy-cuda13x", "cupy-cuda12x", "cupy-cuda11x"),
    "numba": ("numba",),
    "torch": ("torch",),
}


def _smi() -> Optional[str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    line = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    return line or None


def _libraries() -> dict:
    found = {}
    for name, distributions in _PACKAGES.items():
        for distribution in distributions:
            try:
                found[name] = metadata.version(distribution)
                break
            except metadata.PackageNotFoundError:
                continue
    return found


def _apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _apple_chip() -> str:
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "Apple silicon"
    except (OSError, subprocess.SubprocessError):
        return "Apple silicon"


def _mps_expected() -> bool:
    """Fast compatibility hint for the first dispatch inside a user process."""
    try:
        major, minor = (int(part) for part in (platform.mac_ver()[0].split(".") + ["0"])[:2])
    except ValueError:
        return False
    return (major, minor) >= (12, 3)


def _mps_available() -> bool:
    """Probe outside the user process so diagnostic imports cannot affect a port."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import sys, torch; sys.exit(0 if torch.backends.mps.is_available() else 1)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def describe(refresh: bool = False) -> dict:
    """`cuda` is an NVIDIA device. `mps` is an Apple GPU reachable through PyTorch."""
    global _cached
    if _cached is not None and not refresh:
        return _cached
    info: dict = {"cuda": False, "mps": False, "name": None, "libraries": _libraries(), "platform": f"{platform.system()} {platform.machine()}"}
    smi = _smi()
    if smi:
        info.update(cuda=True, name=smi.split(",")[0].strip(), nvidia_smi=smi)
    elif _apple_silicon() and "torch" in info["libraries"] and _mps_expected() and _mps_available():
        info.update(mps=True, name=f"{_apple_chip()} GPU (MPS)")
    _cached = info
    return info


def has_gpu() -> bool:
    info = describe()
    return bool(info["cuda"] or info["mps"])


def usable() -> bool:
    """True when ports may run: an NVIDIA device, or an Apple GPU with PyTorch installed.

    This is called on the first use of a port inside the user's program, so it
    stays cheap. CUDA_ANYTHING_FORCE_DEVICE=1 runs ports with no GPU at all and
    =0 pretends there is none. Both are only useful for testing.
    """
    forced = os.environ.get("CUDA_ANYTHING_FORCE_DEVICE")
    if forced == "1":
        return True
    if forced == "0":
        return False
    if _cached is not None:
        return has_gpu()
    if shutil.which("nvidia-smi"):
        return _smi() is not None
    return _apple_silicon() and "torch" in _libraries() and _mps_expected()
