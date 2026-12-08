import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

CORE = '''
import time

import numpy as np


def pairwise(a, b):
    """Squared distance between every row of a and every row of b, one row at a time."""
    time.sleep(0.004)  # stands in for slow work, so timing tests do not depend on a quiet machine
    out = np.empty((a.shape[0], b.shape[0]), dtype=a.dtype)
    for i in range(a.shape[0]):
        diff = b - a[i]
        out[i] = (diff * diff).sum(axis=1)
    return out


def scale_inplace(x, factor):
    x *= factor


def tiny(v):
    return v + 1
'''

MAIN = '''
import cuda_anything

cuda_anything.activate()

import numpy as np

from mathlib.core import pairwise, scale_inplace, tiny

rng = np.random.default_rng(0)
total = 0.0
for n in (8, 64, 256):
    a = rng.normal(size=(n, 4))
    b = rng.normal(size=(n // 2, 4))
    total += float(pairwise(a, b).sum())
    scale_inplace(a, 2.0)
    total += float(a.sum())
for i in range(2000):
    total += tiny(i)
print(f"{total:.6f}")
print("GPU_CALLS", sum(p.get("gpu_calls", 0) for p in cuda_anything.status()["ports"].values()))
'''

GOOD_PORT = '''
import numpy as np


def pairwise(a, b):
    diff = a[:, None, :] - b[None, :, :]
    return (diff * diff).sum(axis=2)
'''


class Project:
    def __init__(self, root: Path):
        self.root = root

    def run(self, *args, env=None, check=False):
        full_env = dict(os.environ)
        full_env.pop("CUDA_ANYTHING_DISABLE", None)
        full_env.pop("CUDA_ANYTHING_FORCE_DEVICE", None)
        full_env.update(env or {})
        done = subprocess.run([sys.executable, "-m", "cuda_anything", *args], cwd=self.root, env=full_env, capture_output=True, text=True)
        if check and done.returncode != 0:
            raise AssertionError(done.stdout + done.stderr)
        return done

    def python(self, script="main.py", env=None):
        full_env = dict(os.environ)
        full_env.pop("CUDA_ANYTHING_DISABLE", None)
        full_env.update(env or {})
        return subprocess.run([sys.executable, script], cwd=self.root, env=full_env, capture_output=True, text=True)

    def write_port(self, slug: str, source: str):
        folder = self.root / "cuda_ports"
        folder.mkdir(exist_ok=True)
        (folder / f"{slug}.py").write_text(textwrap.dedent(source))

    def record(self, target: str):
        return self.run("record", target, "--", sys.executable, "main.py", check=True)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "mathlib").mkdir()
    (tmp_path / "mathlib" / "__init__.py").write_text("")
    (tmp_path / "mathlib" / "core.py").write_text(CORE)
    (tmp_path / "main.py").write_text(MAIN)
    return Project(tmp_path)


@pytest.fixture
def good_port():
    return GOOD_PORT


needs_recording = pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="recording needs Python 3.12+")
