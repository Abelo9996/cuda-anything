"""Decide whether a port's answer matches the original's.

GPU floating point is not bit-identical to CPU floating point: sums run in a
different order and fused multiply-add changes rounding. So floats are compared
within a tolerance, while everything else (integers, booleans, shapes, dtypes,
strings, structure, NaN and infinity positions) must match exactly.
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

DEFAULT_TOLERANCE = {
    2: (1e-2, 1e-3),  # float16: (rtol, atol)
    4: (1e-4, 1e-6),  # float32
    8: (1e-9, 1e-12),  # float64
    16: (1e-9, 1e-12),  # long double
}


@dataclass(frozen=True)
class Tolerance:
    rtol: Optional[float] = None
    atol: Optional[float] = None

    def __post_init__(self):
        for name, value in (("rtol", self.rtol), ("atol", self.atol)):
            if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")

    @classmethod
    def from_lock(cls, entry: dict):
        values = entry.get("tolerance") or {}
        return cls(rtol=values.get("rtol"), atol=values.get("atol"))

    def for_itemsize(self, itemsize: int) -> tuple:
        rtol, atol = DEFAULT_TOLERANCE.get(itemsize, DEFAULT_TOLERANCE[8])
        return (self.rtol if self.rtol is not None else rtol, self.atol if self.atol is not None else atol)

    def describe(self) -> dict:
        return {"rtol": self.rtol, "atol": self.atol, "defaults": {str(k): v for k, v in DEFAULT_TOLERANCE.items()}}


@dataclass
class Diff:
    where: str
    reason: str
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.where}: {self.reason}" + (f" ({self.detail})" if self.detail else "")


@dataclass
class Stats:
    """Largest float errors seen across everything compared, including values that passed."""

    max_abs: float = 0.0
    max_rel: float = 0.0
    floats: int = 0
    exact: int = 0

    def merge(self, other: "Stats") -> None:
        self.max_abs = max(self.max_abs, other.max_abs)
        self.max_rel = max(self.max_rel, other.max_rel)
        self.floats += other.floats
        self.exact += other.exact


def _is_device_array(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return False
    module = type(value).__module__ or ""
    return hasattr(value, "__cuda_array_interface__") or module.split(".")[0] in ("cupy", "torch", "jax", "cupyx")


def _float_parts(itemsize: int, kind: str) -> int:
    return itemsize // 2 if kind == "c" else itemsize


def _compare_arrays(expected: np.ndarray, actual: Any, tol: Tolerance, where: str, stats: Stats) -> list:
    if _is_device_array(actual):
        return [Diff(where, "the port returned a device array", f"{type(actual).__module__}.{type(actual).__name__}; return host data like the original does")]
    if not isinstance(actual, np.ndarray):
        return [Diff(where, "type differs", f"expected numpy.ndarray, got {type(actual).__name__}")]
    if type(expected) is not type(actual):
        return [Diff(where, "type differs", f"expected {type(expected).__name__}, got {type(actual).__name__}")]
    if expected.dtype != actual.dtype:
        return [Diff(where, "dtype differs", f"expected {expected.dtype}, got {actual.dtype}")]
    if expected.shape != actual.shape:
        return [Diff(where, "shape differs", f"expected {expected.shape}, got {actual.shape}")]
    if isinstance(expected, np.ma.MaskedArray):
        if not np.array_equal(np.ma.getmaskarray(expected), np.ma.getmaskarray(actual)):
            return [Diff(where, "masks differ")]
        # Callers use the fill value as a missing-data sentinel when exporting.
        fill_diffs = compare(expected.fill_value, actual.fill_value, Tolerance(rtol=0, atol=0), where + ".fill_value")
        if fill_diffs:
            return fill_diffs
        return _compare_arrays(np.asarray(expected.filled(0)), np.asarray(actual.filled(0)), tol, where, stats)
    if type(expected) is not np.ndarray:
        expected, actual = np.asarray(expected), np.asarray(actual)
    kind = expected.dtype.kind
    if expected.dtype.names:  # structured: compare field by field, so float fields get a tolerance
        diffs = []
        for name in expected.dtype.names:
            diffs.extend(_compare_arrays(np.asarray(expected[name]), np.asarray(actual[name]), tol, f"{where}[{name!r}]", stats))
        return diffs
    if kind == "c":  # NaN in one part must not hide a difference in the other
        return _compare_arrays(expected.real, actual.real, tol, where + ".real", stats) + _compare_arrays(expected.imag, actual.imag, tol, where + ".imag", stats)
    if kind not in "fc":
        stats.exact += int(expected.size)
        if kind == "O":
            flat_e, flat_a = expected.ravel(), actual.ravel()
            diffs = []
            for i in range(flat_e.size):
                diffs.extend(compare(flat_e[i], flat_a[i], tol, f"{where}[{i}]", stats))
                if len(diffs) >= 3:
                    break
            return diffs
        equal = expected == actual
        if kind in "mM":  # two missing dates are the same answer
            equal = equal | (np.isnat(expected) & np.isnat(actual))
        if not np.all(equal):
            bad = int(np.size(equal) - np.count_nonzero(equal))
            first = np.unravel_index(int(np.argmin(equal)), expected.shape) if expected.ndim else ()
            return [Diff(where, "values differ", f"{bad} of {expected.size} elements, first at index {tuple(int(i) for i in first)}; {kind!r} data must match exactly")]
        return []

    stats.floats += int(expected.size)
    if expected.size == 0:
        return []
    nan_e, nan_a = np.isnan(expected), np.isnan(actual)
    if not np.array_equal(nan_e, nan_a):
        return [Diff(where, "NaN positions differ", f"expected {int(nan_e.sum())} NaN, got {int(nan_a.sum())}")]
    inf_e, inf_a = np.isinf(expected), np.isinf(actual)
    if not np.array_equal(inf_e, inf_a) or not np.array_equal(expected[inf_e], actual[inf_a]):
        return [Diff(where, "infinity positions or signs differ")]
    finite = ~(nan_e | inf_e)
    if not np.any(finite):
        return []
    e = expected[finite]
    a = actual[finite]
    err = np.abs(a - e)
    magnitude = np.abs(e)
    rtol, atol = tol.for_itemsize(_float_parts(expected.dtype.itemsize, kind))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(magnitude > 0, err / magnitude, 0.0)
    stats.max_abs = max(stats.max_abs, float(err.max()))
    stats.max_rel = max(stats.max_rel, float(rel.max()))
    bad = err > (atol + rtol * magnitude)
    if np.any(bad):
        worst = int(np.argmax(err - (atol + rtol * magnitude)))
        index = tuple(int(i[worst]) for i in np.nonzero(finite)) if expected.ndim else ()
        return [
            Diff(
                where,
                "values differ beyond tolerance",
                f"{int(bad.sum())} of {expected.size} elements; worst at index {index}: expected {e[worst].item()!r}, got {a[worst].item()!r}, "
                f"abs err {float(err[worst]):.3g}, rel err {float(rel[worst]):.3g}; allowed rtol {rtol:g}, atol {atol:g}",
            )
        ]
    return []


_active: set = set()  # pairs being compared right now, so an object graph with a cycle ends


def compare(expected: Any, actual: Any, tol: Tolerance = Tolerance(), where: str = "result", stats: Optional[Stats] = None) -> list:
    """Return a list of differences. An empty list means the values match."""
    stats = stats if stats is not None else Stats()
    pair = (id(expected), id(actual))
    if pair in _active:
        return []
    _active.add(pair)
    try:
        return _compare(expected, actual, tol, where, stats)
    finally:
        _active.discard(pair)


def _compare(expected: Any, actual: Any, tol: Tolerance, where: str, stats: Stats) -> list:
    if isinstance(expected, np.ndarray):
        return _compare_arrays(expected, actual, tol, where, stats)
    if _is_device_array(actual):
        return [Diff(where, "the port returned a device value", f"{type(actual).__module__}.{type(actual).__name__}; return host data like the original does")]
    if isinstance(expected, np.generic):
        if not isinstance(actual, np.generic) or expected.dtype != actual.dtype:
            got = getattr(actual, "dtype", type(actual).__name__)
            return [Diff(where, "type differs", f"expected numpy {expected.dtype} scalar, got {got}")]
        return _compare_arrays(np.asarray(expected), np.asarray(actual), tol, where, stats)
    if expected is None or isinstance(expected, (bool, int, str, bytes)):
        stats.exact += 1
        if type(expected) is not type(actual) and not (isinstance(expected, int) and isinstance(actual, int) and not isinstance(expected, bool) and not isinstance(actual, bool)):
            return [Diff(where, "type differs", f"expected {type(expected).__name__}, got {type(actual).__name__}")]
        if expected != actual:
            return [Diff(where, "values differ", f"expected {expected!r}, got {actual!r}")]
        return []
    if isinstance(expected, (float, complex)):
        if not isinstance(actual, type(expected)) or isinstance(actual, bool):
            return [Diff(where, "type differs", f"expected {type(expected).__name__}, got {type(actual).__name__}")]
        return _compare_arrays(np.asarray(expected), np.asarray(type(expected)(actual)), tol, where, stats)
    if isinstance(expected, (tuple, list)):
        if type(expected) is not type(actual):
            return [Diff(where, "type differs", f"expected {type(expected).__name__}, got {type(actual).__name__}")]
        if len(expected) != len(actual):
            return [Diff(where, "length differs", f"expected {len(expected)}, got {len(actual)}")]
        diffs = []
        for i, (e, a) in enumerate(zip(expected, actual)):
            diffs.extend(compare(e, a, tol, f"{where}[{i}]", stats))
        return diffs
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [Diff(where, "type differs", f"expected dict, got {type(actual).__name__}")]
        if set(expected) != set(actual):
            missing = sorted(map(repr, set(expected) - set(actual)))[:5]
            extra = sorted(map(repr, set(actual) - set(expected)))[:5]
            return [Diff(where, "keys differ", f"missing {missing}, unexpected {extra}")]
        diffs = []
        for key in expected:
            diffs.extend(compare(expected[key], actual[key], tol, f"{where}[{key!r}]", stats))
        return diffs
    if type(expected) is not type(actual):
        return [Diff(where, "type differs", f"expected {type(expected).__name__}, got {type(actual).__name__}")]
    if isinstance(expected, types.MethodType):
        # Two copies of one object hold "the same" bound method without being equal. Compare what it is bound to by name.
        same = expected.__func__.__qualname__ == actual.__func__.__qualname__ and type(expected.__self__) is type(actual.__self__)
        stats.exact += 1
        return [] if same else [Diff(where, "values differ", f"bound to {expected.__func__.__qualname__}, got {actual.__func__.__qualname__}")]
    if isinstance(expected, (types.FunctionType, types.BuiltinFunctionType)):
        same = (expected.__module__, expected.__qualname__) == (actual.__module__, actual.__qualname__)
        stats.exact += 1
        return [] if same else [Diff(where, "values differ", f"function {expected.__qualname__}, got {actual.__qualname__}")]
    if isinstance(expected, np.random.RandomState):
        return compare(expected.get_state(legacy=False), actual.get_state(legacy=False), tol, where + " (random state)", stats)
    if isinstance(expected, np.random.Generator):
        return compare(expected.bit_generator.state, actual.bit_generator.state, tol, where + " (random state)", stats)
    if not isinstance(expected, type):
        state = dict(vars(expected)) if hasattr(expected, "__dict__") else {}
        other = dict(vars(actual)) if hasattr(actual, "__dict__") else {}
        for klass in type(expected).__mro__:
            for slot in getattr(klass, "__slots__", ()) or ():
                if isinstance(slot, str) and hasattr(expected, slot):
                    state[slot] = getattr(expected, slot)
                if isinstance(slot, str) and hasattr(actual, slot):
                    other[slot] = getattr(actual, slot)
        if state or other:
            return compare(state, other, tol, where + ".__dict__", stats)
    try:
        same = expected == actual
        if isinstance(same, (bool, np.bool_)):
            stats.exact += 1
            return [] if same else [Diff(where, "values differ", f"{type(expected).__name__} objects compare unequal")]
    except Exception as error:
        return [Diff(where, "cannot compare", f"{type(expected).__name__}: {error}")]
    return [Diff(where, "cannot compare", f"values of type {type(expected).__name__} are not supported yet")]
