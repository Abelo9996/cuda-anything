"""Time the original against the port on the recorded calls.

Both sides are timed the way a caller sees them: host data in, host data out.
For the port that includes copying to the GPU and back. The first port call is
timed separately because it usually compiles kernels.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import devices
from .cases import Case, invoke, load_cases
from .targets import Target, load_original, load_port
from .verify import input_digest

MAX_BENCH_CASES = 40


@dataclass
class Row:
    case: str
    nbytes: int
    original: float
    port: float

    @property
    def speedup(self) -> float:
        return self.original / self.port if self.port > 0 else math.inf


@dataclass
class BenchReport:
    target: str
    rows: list = field(default_factory=list)
    cold_seconds: float = 0.0
    min_bytes: int = 0  # use the port only for inputs at least this large
    never: bool = False  # no cutoff met the aggregate savings threshold
    device: dict = field(default_factory=dict)
    input_fingerprint: str = ""

    @property
    def original_total(self) -> float:
        return sum(row.original for row in self.rows)

    @property
    def port_total(self) -> float:
        return sum(row.port for row in self.rows)

    @property
    def speedup_all(self) -> float:
        """If the port handled every call."""
        return self.original_total / self.port_total if self.port_total > 0 else math.inf

    @property
    def speedup_dispatched(self) -> float:
        """If the port only handled inputs at or above min_bytes."""
        if self.never:
            return 1.0
        mixed = sum(row.port if row.nbytes >= self.min_bytes else row.original for row in self.rows)
        return self.original_total / mixed if mixed > 0 else math.inf

    def to_json(self) -> dict:
        return {
            "target": self.target,
            "input_fingerprint": self.input_fingerprint,
            "cases": len(self.rows),
            "original_seconds": self.original_total,
            "port_seconds": self.port_total,
            "port_first_call_seconds": self.cold_seconds,
            "speedup_if_port_takes_every_call": self.speedup_all,
            "speedup_with_size_cutoff": self.speedup_dispatched,
            "min_bytes": None if self.never else self.min_bytes,
            "port_wins_somewhere": not self.never,
            "rows": [{"case": r.case, "input_bytes": r.nbytes, "original_seconds": r.original, "port_seconds": r.port} for r in self.rows],
            "device": self.device,
            "benched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }


def _time(function, case: Case, budget: float, max_runs: int) -> float:
    """Best of several runs. Arguments are rebuilt outside the timed region."""
    best = math.inf
    spent = 0.0
    runs = 0
    while runs < max_runs and (runs < 2 or spent < budget):
        objects = case.fresh_args()
        started = time.perf_counter()
        invoke(function, case.signature, objects)
        elapsed = time.perf_counter() - started
        best = min(best, elapsed)
        spent += elapsed
        runs += 1
    return best


MARGIN = 0.9  # the port has to save at least 10% of the time, or timing noise could "win"


def choose_cutoff(rows: list) -> tuple:
    """Pick the input size from which the port should take over. Returns (min_bytes, never)."""
    if not rows:
        return 0, True
    sizes = sorted({row.nbytes for row in rows})
    original_total = sum(row.original for row in rows)
    best_total, best = original_total, None
    for cutoff in sizes:
        total = sum(row.port if row.nbytes >= cutoff else row.original for row in rows)
        if total < best_total:
            best_total, best = total, cutoff
    if best is None or best_total > MARGIN * original_total:
        return 0, True
    return (0 if best == sizes[0] else best), False


def bench(target: Target, budget: float = 0.3, max_runs: int = 7) -> BenchReport:
    report = BenchReport(target=target.spec, device=devices.describe())
    cases = load_cases(target.cases_dir)
    if not cases:
        return report
    report.input_fingerprint = input_digest(target, cases).hexdigest()
    if len(cases) > MAX_BENCH_CASES:
        ordered = sorted(cases, key=lambda c: c.nbytes)
        step = len(ordered) / MAX_BENCH_CASES
        cases = [ordered[int(i * step)] for i in range(MAX_BENCH_CASES)]
    original = load_original(target)
    port = load_port(target)

    first = cases[0]
    objects = first.fresh_args()
    started = time.perf_counter()
    invoke(port, first.signature, objects)
    report.cold_seconds = time.perf_counter() - started

    for case in cases:
        report.rows.append(Row(case.name, case.nbytes, _time(original, case, budget, max_runs), _time(port, case, budget, max_runs)))
    report.min_bytes, report.never = choose_cutoff(report.rows)
    return report


def save(target: Target, report: BenchReport) -> Path:
    target.state_dir.mkdir(parents=True, exist_ok=True)
    path = target.state_dir / "bench.json"
    path.write_text(json.dumps(report.to_json(), indent=2) + "\n")
    return path
