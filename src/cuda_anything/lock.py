"""cuda-anything.lock: which ports are switched on, and the evidence for each."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

LOCK_NAME = "cuda-anything.lock"


def find_root(start: Optional[Path] = None) -> Optional[Path]:
    current = Path(start or Path.cwd()).resolve()
    for folder in [current, *current.parents]:
        if (folder / LOCK_NAME).is_file():
            return folder
    return None


def read(root: Path) -> dict:
    path = Path(root) / LOCK_NAME
    if not path.is_file():
        return {"version": 1, "ports": {}}
    data = json.loads(path.read_text())
    data.setdefault("ports", {})
    return data


def write(root: Path, data: dict) -> Path:
    path = Path(root) / LOCK_NAME
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return path
