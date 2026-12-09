"""Switch verified ports in at run time.

Call `cuda_anything.activate()` once, before your own modules are imported.
Each enabled function is replaced by a wrapper that uses the GPU port when a
CUDA device is present and the input is large enough, and the original
otherwise. Set CUDA_ANYTHING_DISABLE=1 to run the original everywhere.
"""

from __future__ import annotations

import importlib.abc
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

from . import devices, lock
from .targets import Target, load_port, resolve

_state: dict = {"root": None, "ports": {}, "active": False, "reason": "activate() has not been called"}


def _nbytes(value, depth: int = 0) -> int:
    size = getattr(value, "nbytes", None)
    if isinstance(size, int):
        return size
    if depth > 4:
        return 0
    if isinstance(value, dict):
        return sum(_nbytes(item, depth + 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_nbytes(item, depth + 1) for item in value)
    return 0


class _Port:
    def __init__(self, target: Target, entry: dict):
        self.target = target
        self.min_bytes = int(entry.get("min_bytes") or 0)
        self.mutates = bool(entry.get("mutates_arguments"))
        self.function = None
        self.broken: Optional[str] = None
        self.gpu_calls = 0
        self.cpu_calls = 0
        self.fallbacks = 0

    def wrap(self, original):
        if getattr(original, "__cuda_anything_original__", None) is not None:
            return original

        def dispatched(*args, **kwargs):
            if self.broken is not None or (self.min_bytes and _nbytes(args) + _nbytes(kwargs) < self.min_bytes):
                self.cpu_calls += 1
                return original(*args, **kwargs)
            if self.function is None:
                try:
                    if not devices.usable():
                        raise RuntimeError("no GPU on this machine")
                    self.function = load_port(self.target)
                except Exception as error:
                    self.broken = f"{type(error).__name__}: {error}"
                    self.cpu_calls += 1
                    return original(*args, **kwargs)
            try:
                result = self.function(*args, **kwargs)
            except Exception as error:
                if self.mutates:
                    raise  # the arguments may be half written; the original cannot safely take over
                self.fallbacks += 1
                if self.fallbacks == 1:
                    warnings.warn(f"cuda-anything: port of {self.target.spec} raised {type(error).__name__}: {error}. Using the original.", RuntimeWarning, stacklevel=2)
                self.cpu_calls += 1
                return original(*args, **kwargs)
            self.gpu_calls += 1
            return result

        dispatched.__name__ = getattr(original, "__name__", "dispatched")
        dispatched.__qualname__ = getattr(original, "__qualname__", dispatched.__name__)
        dispatched.__doc__ = getattr(original, "__doc__", None)
        dispatched.__module__ = getattr(original, "__module__", None)
        dispatched.__wrapped__ = original
        dispatched.__cuda_anything_original__ = original
        return dispatched


def _install(module, port: _Port) -> None:
    parts = port.target.qualname.split(".")
    owner = module
    for part in parts[:-1]:
        owner = getattr(owner, part)
    raw = owner.__dict__.get(parts[-1]) if isinstance(owner, type) else None
    original = getattr(owner, parts[-1])
    wrapped = port.wrap(raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else original)
    if isinstance(raw, staticmethod):
        wrapped = staticmethod(wrapped)
    elif isinstance(raw, classmethod):
        wrapped = classmethod(wrapped)
    setattr(owner, parts[-1], wrapped)


class _Loader:
    def __init__(self, loader, ports):
        self._ca_loader = loader
        self._ca_ports = ports

    def __getattr__(self, name):
        return getattr(self._ca_loader, name)

    def create_module(self, spec):
        return self._ca_loader.create_module(spec)

    def exec_module(self, module):
        self._ca_loader.exec_module(module)
        for port in self._ca_ports:
            try:
                _install(module, port)
            except Exception as error:
                port.broken = f"could not install: {type(error).__name__}: {error}"


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, by_module):
        self.by_module = by_module

    def find_spec(self, fullname, path=None, target=None):
        ports = self.by_module.get(fullname)
        if not ports:
            return None
        del self.by_module[fullname]
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader, ports)
        return spec


def activate(root=None) -> bool:
    """Switch on every port listed in cuda-anything.lock. Returns True if any was installed."""
    if _state["active"]:
        return bool(_state["ports"])
    if os.environ.get("CUDA_ANYTHING_DISABLE") == "1":
        _state["reason"] = "CUDA_ANYTHING_DISABLE=1"
        return False
    found = Path(root).resolve() if root else lock.find_root()
    if found is None:
        _state["reason"] = "no cuda-anything.lock found"
        return False
    by_module: dict = {}
    for slug, entry in lock.read(found).get("ports", {}).items():
        try:
            target = resolve(entry["spec"], found)
        except Exception as error:
            _state["ports"][slug] = f"skipped: {error}"
            continue
        if not target.module:
            _state["ports"][slug] = "skipped: the file is not importable as a module"
            continue
        port = _Port(target, entry)
        _state["ports"][slug] = port
        try:
            from .compare import Tolerance
            from .verify import code_fingerprint

            Tolerance.from_lock(entry)
            if entry.get("code_fingerprint") != code_fingerprint(target):
                port.broken = "stale: the original or the port changed after it was verified"
        except Exception as error:
            port.broken = f"stale check failed: {type(error).__name__}: {error}"
        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        try:
            if main_file and Path(main_file).resolve() == target.file.resolve():
                port.broken = "the function is defined in the script being run; move it into a module to switch it"
        except OSError:
            pass
        loaded = sys.modules.get(target.module)
        if loaded is not None:
            try:
                _install(loaded, port)
            except Exception as error:
                port.broken = f"could not install: {type(error).__name__}: {error}"
        else:
            by_module.setdefault(target.module, []).append(port)
    if by_module:
        sys.meta_path.insert(0, _Finder(by_module))
    _state.update(root=found, active=True, reason="")
    report = os.environ.get("CUDA_ANYTHING_STATUS_FILE")
    if report:
        import atexit
        import json

        def _write_status() -> None:
            try:
                with open(report, "w") as handle:
                    json.dump(status(), handle)
            except OSError:
                pass

        atexit.register(_write_status)
    return bool(_state["ports"])


def status() -> dict:
    """What happened so far: per port, how many calls went to the GPU and to the CPU."""
    out = {"active": _state["active"], "reason": _state["reason"], "ports": {}}
    for slug, port in _state["ports"].items():
        if isinstance(port, str):
            out["ports"][slug] = {"state": port}
        else:
            out["ports"][slug] = {
                "spec": port.target.spec,
                "gpu_calls": port.gpu_calls,
                "cpu_calls": port.cpu_calls,
                "fallbacks": port.fallbacks,
                "min_bytes": port.min_bytes,
                "state": port.broken or "ok",
            }
    return out
