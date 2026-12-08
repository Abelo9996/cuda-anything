"""Replay recorded calls through the port and compare with the original."""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import devices
from .cases import Case, invoke, load_cases
from .compare import Diff, Stats, Tolerance, compare
from .targets import Target, function_source, load_original, load_port

MAX_VARIANTS = 50


@dataclass
class Failure:
    case: str
    kind: str  # replay | fresh input | port raised | original not reproducible
    diffs: list = field(default_factory=list)
    error: str = ""


@dataclass
class VerifyReport:
    target: str
    cases: int = 0
    passed: int = 0
    fresh_run: int = 0
    fresh_passed: int = 0
    fresh_skipped: int = 0
    fresh_unavailable: int = 0
    failures: list = field(default_factory=list)
    stats: Stats = field(default_factory=Stats)
    mutates: bool = False
    fingerprint: str = ""
    device: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.cases > 0 and not self.failures

    def to_json(self) -> dict:
        return {
            "target": self.target,
            "ok": self.ok,
            "cases": self.cases,
            "passed": self.passed,
            "fresh_inputs_run": self.fresh_run,
            "fresh_inputs_passed": self.fresh_passed,
            "fresh_inputs_skipped": self.fresh_skipped,
            "fresh_inputs_unavailable": self.fresh_unavailable,
            "max_abs_error": self.stats.max_abs,
            "max_rel_error": self.stats.max_rel,
            "floats_compared": self.stats.floats,
            "exact_values_compared": self.stats.exact,
            "mutates_arguments": self.mutates,
            "failures": [
                {"case": f.case, "kind": f.kind, "error": f.error, "diffs": [str(d) for d in f.diffs[:5]]} for f in self.failures[:20]
            ],
            "fingerprint": self.fingerprint,
            "device": self.device,
            "seconds": round(self.seconds, 3),
            "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }


def fingerprint(target: Target, cases: list, tol: Tolerance) -> str:
    """Changes when the original, the port, the recorded cases or the tolerance change."""
    digest = hashlib.sha256()
    digest.update(_source_bytes(target))
    digest.update(b"\0")
    for case in cases:
        digest.update(case.sha256().encode())
    digest.update(json.dumps([tol.rtol, tol.atol]).encode())
    return digest.hexdigest()


def _source_bytes(target: Target) -> bytes:
    """The original function and the port, with line endings normalized.

    Git checks files out with CRLF on Windows. Without this, a port verified on
    one system would look changed on another.
    """
    original = function_source(target.file, target.qualname).replace("\r\n", "\n").encode()
    port = target.port_file.read_bytes().replace(b"\r\n", b"\n") if target.port_file.is_file() else b""
    return original + b"\0" + port


def code_fingerprint(target: Target) -> str:
    """Only the original function and the port file. Cheap enough to check every time the app starts."""
    return hashlib.sha256(_source_bytes(target)).hexdigest()


def _outcome(function, case: Case, objects: dict):
    ret = invoke(function, case.signature, objects)
    return ret, objects


def _diff_call(expected_ret, expected_after: dict, got_ret, got_after: dict, tol: Tolerance, stats: Stats) -> list:
    diffs = compare(expected_ret, got_ret, tol, "return value", stats)
    for name, value in expected_after.items():
        diffs.extend(compare(value, got_after[name], tol, f"argument `{name}` after the call", stats))
    return diffs


def _shuffled(case: Case, seed: int) -> Optional[dict]:
    """The same call with every array's values shuffled: same shapes and dtypes, new data.

    Arrays are looked for in containers and inside objects (a method's `self`).
    Returns None when the call holds no array that can be shuffled.
    """
    objects = case.fresh_args()
    rng = np.random.default_rng(seed)
    changed = False
    seen = set()

    def visit(value, depth=0):
        nonlocal changed
        if id(value) in seen or depth > 5:
            return
        seen.add(id(value))
        if isinstance(value, np.ndarray):
            if value.size > 1 and value.dtype.kind in "fciub" and value.flags.writeable:
                # Assign through the array itself. reshape(-1) copies arrays that are not C-ordered,
                # and the shuffle would then be written to a temporary.
                value[...] = rng.permutation(value.ravel()).reshape(value.shape)
                changed = True
        elif isinstance(value, dict):
            for item in value.values():
                visit(item, depth + 1)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item, depth + 1)
        elif hasattr(value, "__dict__") and not isinstance(value, type) and not callable(value):
            visit(vars(value), depth + 1)

    visit(objects)
    return objects if changed else None


def verify(target: Target, tol: Tolerance = Tolerance(), fresh_inputs: bool = True) -> VerifyReport:
    started = time.perf_counter()
    report = VerifyReport(target=target.spec, device=devices.describe())
    cases = load_cases(target.cases_dir)
    report.cases = len(cases)
    report.fingerprint = fingerprint(target, cases, tol)
    if not cases:
        return report
    original = load_original(target)
    port = load_port(target)
    report.mutates = any(case.mutates for case in cases)

    # The recording must be reproducible, or nothing can be checked against it.
    for case in cases[:3]:
        ret, after = _outcome(original, case, case.fresh_args())
        diffs = _diff_call(case.expected_return(), case.expected_after(), ret, after, tol, Stats())
        if diffs:
            report.failures.append(Failure(case.name, "original not reproducible", diffs))
    if report.failures:
        report.seconds = time.perf_counter() - started
        return report

    for case in cases:
        try:
            ret, after = _outcome(port, case, case.fresh_args())
        except Exception as error:
            tail = traceback.format_exception_only(type(error), error)[-1].strip()
            report.failures.append(Failure(case.name, "port raised", error=tail))
            continue
        diffs = _diff_call(case.expected_return(), case.expected_after(), ret, after, tol, report.stats)
        if diffs:
            report.failures.append(Failure(case.name, "replay", diffs))
        else:
            report.passed += 1

    if fresh_inputs:
        step = max(1, len(cases) // MAX_VARIANTS)
        for position, case in enumerate(cases[::step][:MAX_VARIANTS]):
            seed = 1000 + position
            first = _shuffled(case, seed)
            if first is None:
                report.fresh_unavailable += 1  # nothing in this call can be shuffled
                continue
            try:
                expected_ret, expected_after = _outcome(original, case, first)
            except Exception:
                report.fresh_skipped += 1  # the original itself rejects this input
                continue
            report.fresh_run += 1
            try:
                ret, after = _outcome(port, case, _shuffled(case, seed))
            except Exception as error:
                tail = traceback.format_exception_only(type(error), error)[-1].strip()
                report.failures.append(Failure(case.name, "fresh input", error=tail))
                continue
            diffs = _diff_call(expected_ret, expected_after, ret, after, tol, report.stats)
            if diffs:
                report.failures.append(Failure(case.name, "fresh input", diffs))
            else:
                report.fresh_passed += 1

    report.seconds = time.perf_counter() - started
    return report


def save(target: Target, report: VerifyReport) -> Path:
    target.state_dir.mkdir(parents=True, exist_ok=True)
    path = target.state_dir / "verify.json"
    path.write_text(json.dumps(report.to_json(), indent=2) + "\n")
    return path
