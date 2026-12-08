"""Run the user's program with the probe attached."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Optional

PROBE_DIR = Path(__file__).parent / "_probe"


def run_with_probe(command: list, root: Path, mode: str, out: Path, extra_env: Optional[dict] = None) -> tuple:
    """Returns (exit code, wall seconds). The program's own output goes straight to the terminal."""
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(extra_env or {})
    env["CUDA_ANYTHING_MODE"] = mode
    env["CUDA_ANYTHING_OUT"] = str(out)
    env["CUDA_ANYTHING_DISABLE"] = "1"  # measure and record the original, never a port
    env["PYTHONPATH"] = str(PROBE_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    started = time.perf_counter()
    try:
        code = subprocess.call(command, cwd=root, env=env)
    except FileNotFoundError:
        raise SystemExit(f"cuda-anything: command not found: {command[0]}")
    return code, time.perf_counter() - started
