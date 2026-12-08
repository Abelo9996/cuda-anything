"""Name a function, find its file, load it."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

STATE_DIR = ".cuda-anything"
PORTS_DIR = "cuda_ports"


class TargetError(Exception):
    pass


@dataclass(frozen=True)
class Target:
    spec: str
    root: Path
    file: Path
    qualname: str
    module: Optional[str]

    @property
    def slug(self) -> str:
        left = self.module or self.file.stem
        return re.sub(r"[^A-Za-z0-9]+", "_", f"{left}.{self.qualname}").strip("_")

    @property
    def name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def state_dir(self) -> Path:
        return self.root / STATE_DIR / "targets" / self.slug

    @property
    def cases_dir(self) -> Path:
        return self.state_dir / "cases"

    @property
    def port_file(self) -> Path:
        return self.root / PORTS_DIR / f"{self.slug}.py"

    @property
    def task_file(self) -> Path:
        return self.root / PORTS_DIR / f"{self.slug}.TASK.md"


def _search_bases(root: Path) -> list[Path]:
    return [root, root / "src"]


def resolve(spec: str, root: Path) -> Target:
    """Accepts `package.module:function`, `path/to/file.py:function` or `...:Class.method`."""
    root = Path(root).resolve()
    if ":" not in spec:
        raise TargetError(f"`{spec}` is not a target. Write it as module:function or path/file.py:function.")
    left, qualname = spec.rsplit(":", 1)
    if not qualname:
        raise TargetError(f"`{spec}` has no function name after the colon.")
    module: Optional[str] = None
    if left.endswith(".py") or "/" in left or "\\" in left:
        file = (root / left).resolve()
        if not file.is_file():
            raise TargetError(f"{file} does not exist.")
        bases = [root] if (root / "src" / "__init__.py").is_file() else _search_bases(root)  # src/ may itself be the package
        for base in bases:
            try:
                rel = file.relative_to(base)
            except ValueError:
                continue
            parts = list(rel.with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts.pop()
            if parts and all(part.isidentifier() for part in parts):
                module = ".".join(parts)
                if base != root:
                    break
    else:
        module = left
        rel = Path(*left.split("."))
        file = None
        for base in _search_bases(root):
            for candidate in (base / rel.with_suffix(".py"), base / rel / "__init__.py"):
                if candidate.is_file():
                    file = candidate.resolve()
                    break
            if file:
                break
        if file is None:
            # Not part of this project: maybe an installed dependency.
            add_import_paths(root)
            try:
                found = importlib.util.find_spec(left)
            except (ImportError, ValueError):
                found = None
            if found is not None and found.origin and found.origin.endswith(".py"):
                file = Path(found.origin).resolve()
        if file is None:
            raise TargetError(f"cannot find module `{left}` under {root}, under {root / 'src'} or among the installed packages.")
    if qualname_lines(file).get(qualname) is None:
        known = ", ".join(sorted(qualname_lines(file))[:12]) or "(none)"
        raise TargetError(f"no function `{qualname}` in {file}. Functions there: {known}")
    return Target(spec=spec, root=root, file=file, qualname=qualname, module=module)


def read_source(file: Path) -> str:
    """A Python file as text, decoded the way Python itself decodes it (UTF-8 unless the file says otherwise)."""
    with tokenize.open(str(file)) as handle:
        return handle.read()


def qualname_lines(file: Path) -> dict[str, int]:
    """Map every function in a file to its first line, by qualified name."""
    try:
        tree = ast.parse(read_source(file), filename=str(file))
    except (OSError, SyntaxError, ValueError):
        return {}
    out: dict[str, int] = {}

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                line = min([child.lineno] + [d.lineno for d in child.decorator_list])
                out.setdefault(name, line)
                walk(child, name + ".<locals>.")
            elif isinstance(child, ast.ClassDef):
                walk(child, prefix + child.name + ".")
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def function_source(file: Path, qualname: str) -> str:
    """Source text of one function, used to notice when the original changes."""
    text = read_source(file)
    tree = ast.parse(text, filename=str(file))
    found = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                if name == qualname:
                    found.append(child)
                walk(child, name + ".<locals>.")
            elif isinstance(child, ast.ClassDef):
                walk(child, prefix + child.name + ".")
            else:
                walk(child, prefix)

    walk(tree, "")
    if not found:
        raise TargetError(f"no function `{qualname}` in {file}")
    return ast.get_source_segment(text, found[0]) or ""


def add_import_paths(root: Path) -> None:
    for base in reversed(_search_bases(Path(root))):
        text = str(base)
        if base.is_dir() and text not in sys.path:
            sys.path.insert(0, text)


def load_module(target: Target):
    add_import_paths(target.root)
    if target.module:
        return importlib.import_module(target.module)
    name = "_cuda_anything_target_" + target.slug
    spec = importlib.util.spec_from_file_location(name, target.file)
    if spec is None or spec.loader is None:
        raise TargetError(f"cannot load {target.file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def get_attr(module, qualname: str):
    """The plain function behind a name: unwraps our own dispatcher, classmethods and staticmethods."""
    parts = qualname.split(".")
    owner = module
    for part in parts[:-1]:
        if part == "<locals>":
            raise TargetError("functions defined inside other functions cannot be loaded for replay")
        owner = getattr(owner, part)
    raw = owner.__dict__.get(parts[-1]) if isinstance(owner, type) else None
    obj = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else getattr(owner, parts[-1])
    return getattr(obj, "__cuda_anything_original__", obj)


CO_GENERATOR, CO_COROUTINE, CO_ASYNC_GENERATOR = 0x20, 0x80, 0x200


def load_original(target: Target):
    try:
        function = get_attr(load_module(target), target.qualname)
    except AttributeError as error:
        raise TargetError(f"cannot load `{target.spec}`: {error}") from error
    code = getattr(function, "__code__", None)
    if code is None:
        raise TargetError(f"`{target.spec}` is not a plain Python function.")
    if code.co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR):
        raise TargetError(f"`{target.spec}` is a generator or an async function. Those cannot be ported yet.")
    try:
        same_file = Path(code.co_filename).resolve() == target.file.resolve()
    except OSError:
        same_file = False
    if getattr(function, "__wrapped__", None) is not None or code.co_name != target.name or not same_file:
        # The recorder sees the inner function, the running program calls the decorated one.
        # A port would replace the decorator too and silently change results.
        raise TargetError(
            f"`{target.spec}` is wrapped by a decorator. A port would bypass the decorator, so it is refused. "
            "Port an undecorated helper that the decorated function calls instead."
        )
    return function


def load_port(target: Target):
    if not target.port_file.is_file():
        raise TargetError(f"no port yet at {target.port_file}. Run `cuda-anything port {target.spec}` to start one.")
    add_import_paths(target.root)
    name = "_cuda_anything_port_" + target.slug
    spec = importlib.util.spec_from_file_location(name, target.port_file)
    if spec is None or spec.loader is None:
        raise TargetError(f"cannot load {target.port_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    function = getattr(module, target.name, None)
    if not callable(function):
        raise TargetError(f"{target.port_file} must define a function named `{target.name}`.")
    return function
