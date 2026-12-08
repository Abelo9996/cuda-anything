"""Find the functions worth porting.

A good candidate spends a lot of time in its own code plus the library calls it
makes (NumPy, SciPy, plain loops), and is not called millions of times with
tiny inputs. Time spent in other functions of the same project is charged to
those functions, so `main()` does not top the list.
"""

from __future__ import annotations

import ast
import pstats
from dataclasses import dataclass, field
from pathlib import Path

from .targets import qualname_lines, read_source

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
    inside: list = field(default_factory=list)  # where the time goes inside installed packages


@dataclass
class Step:
    """One function on the way down into an installed package."""

    spec: str
    seconds: float
    share: float
    calls: int
    portable: bool  # a plain, undecorated function or method that `record` accepts


def _in_project(filename: str, root: Path) -> bool:
    if not filename or filename.startswith("<"):
        return False
    try:
        rel = Path(filename).resolve().relative_to(root)
    except (ValueError, OSError):
        return False
    return not (NOT_PROJECT & set(rel.parts))


PACKAGE_DIRS = ("site-packages", "dist-packages")
DOMINANT = 0.8  # a callee is followed while it holds this much of its caller's time


def _package_module(filename: str):
    """`sklearn.manifold._mds` for a file inside site-packages, None for anything else."""
    parts = Path(filename).parts
    for marker in PACKAGE_DIRS:
        if marker in parts:
            rest = list(parts[len(parts) - parts[::-1].index(marker) :])
            if not rest or not rest[-1].endswith(".py"):
                return None
            rest[-1] = rest[-1][:-3]
            if rest[-1] == "__init__":
                rest.pop()
            return ".".join(rest) or None
    return None


def _decorated(filename: str) -> set:
    try:
        tree = ast.parse(read_source(Path(filename)), filename=filename)
    except (OSError, SyntaxError, ValueError):
        return set()
    return {
        min([node.lineno] + [d.lineno for d in node.decorator_list])
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.decorator_list
    }


def _descend(start, stats: dict, callees: dict, root: Path, total: float, cache: dict) -> list:
    """Follow the time from a project function down into installed packages.

    At every step the callee that holds most of the time is followed, until the
    time splits up. The last function reached is the one worth porting.
    """
    steps: list = []
    node, node_time, seen = start, stats[start][3], {start}
    for _ in range(60):
        # Built-ins such as sum() and map() (file "~") are passed through: the Python code they call is what counts.
        options = {callee: seconds for callee, seconds in callees.get(node, {}).items() if callee not in seen and not callee[0].startswith("<")}
        if not options:
            break
        best = max(options, key=options.get)
        if options[best] < DOMINANT * node_time:
            break
        if _in_project(best[0], root) and not best[2].startswith("<"):
            break  # another function of the project, which has its own row (comprehensions and lambdas are passed through)
        seen.add(best)
        node, node_time = best, min(node_time, options[best])  # a built-in is shared by all its callers
        filename, line, name = best
        module = _package_module(filename)
        if module is None:
            continue
        if filename not in cache:
            cache[filename] = ({v: k for k, v in qualname_lines(Path(filename)).items()}, _decorated(filename))
        names, decorated = cache[filename]
        qualname = names.get(line)
        if qualname is None or "<locals>" in qualname:
            continue
        steps.append(Step(f"{module}:{qualname}", node_time, node_time / total, stats[best][1], line not in decorated))
    while steps and not steps[-1].portable:
        steps.pop()
    return steps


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
    callees: dict = {}
    for callee, entry in stats.items():
        for caller, numbers in entry[4].items():
            callees.setdefault(caller, {})[callee] = numbers[3]

    def nested(key) -> bool:
        # Generator expressions, comprehensions and lambdas are part of the function that holds them.
        return key[2].startswith("<") and key[2] != "<module>"

    def elsewhere(key, seen) -> float:
        """Time below `key` that belongs to other named functions of the project."""
        seconds = 0.0
        for callee, spent in callees.get(key, {}).items():
            if callee in seen or callee not in project:
                continue
            seconds += elsewhere(callee, seen | {callee}) if nested(callee) else spent
        return seconds

    own = {key: stats[key][3] - elsewhere(key, {key}) for key in project}  # cumulative time minus other project functions
    names_by_file: dict = {}
    keys: dict = {}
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
        keys[id(out[-1])] = key
    out.sort(key=lambda c: c.seconds, reverse=True)
    cache: dict = {}
    for candidate in out[:5]:
        candidate.inside = _descend(keys[id(candidate)], stats, callees, root, total, cache)
    return out, total
