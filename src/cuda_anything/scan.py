"""Find the functions worth porting.

A good candidate spends a lot of time in its own code plus the library calls it
makes (NumPy, SciPy, plain loops), and is not called millions of times with
tiny inputs. Time spent in other functions of the same project is charged to
those functions, so `main()` does not top the list.
"""

from __future__ import annotations

import pstats
from dataclasses import dataclass
from pathlib import Path

from .targets import qualname_lines

NOT_PROJECT = {"site-packages", "dist-packages", ".venv", "venv", ".tox", ".nox", "node_modules", "cuda_ports"}


@dataclass
class Candidate:
    spec: str
    file: str
    line: int
    calls: int
    seconds: float
    share: float
    per_call: float
    hint: str


def _in_project(filename: str, root: Path) -> bool:
    if not filename or filename.startswith("<"):
        return False
    try:
        rel = Path(filename).resolve().relative_to(root)
    except (ValueError, OSError):
        return False
    return not (NOT_PROJECT & set(rel.parts))


def rank(profile_dir: Path, root: Path) -> tuple:
    """Returns (candidates sorted by time, total profiled seconds)."""
    root = Path(root).resolve()
    merged = None
    for path in sorted(Path(profile_dir).glob("*.pstats")):
        if merged is None:
            merged = pstats.Stats(str(path))
        else:
            merged.add(str(path))
    if merged is None:
        return [], 0.0
    stats = merged.stats  # type: ignore[attr-defined]
    total = sum(entry[2] for entry in stats.values()) or 1e-12
    project = {key for key in stats if _in_project(key[0], root)}
    own = {key: stats[key][3] for key in project}  # cumulative time
    for callee in project:
        for caller, numbers in stats[callee][4].items():
            if caller in own and caller != callee:
                own[caller] -= numbers[3]
    names_by_file: dict = {}
    out = []
    for key in project:
        filename, line, name = key
        if name.startswith("<") and name != "<lambda>":
            continue
        seconds = max(own[key], 0.0)
        calls = stats[key][1]
        lines = names_by_file.setdefault(filename, {v: k for k, v in qualname_lines(Path(filename)).items()})
        qualname = lines.get(line)
        if qualname is None or "<locals>" in qualname or name == "<lambda>":
            continue
        rel = str(Path(filename).resolve().relative_to(root)).replace("\\", "/")
        per_call = seconds / calls if calls else 0.0
        hint = ""
        if calls >= 10_000 and per_call < 50e-6:
            hint = "many tiny calls: port its caller instead"
        elif per_call < 1e-3:
            hint = "short calls: transfer cost may eat the gain"
        out.append(Candidate(f"{rel}:{qualname}", rel, line, calls, seconds, seconds / total, per_call, hint))
    out.sort(key=lambda c: c.seconds, reverse=True)
    return out, total
