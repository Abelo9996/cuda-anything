"""Regression tests for bugs found by an independent review."""

import json
import sys

import numpy as np
import pytest

from conftest import needs_recording
from cuda_anything.bench import Row, choose_cutoff
from cuda_anything.compare import compare

FORCE = {"CUDA_ANYTHING_FORCE_DEVICE": "1"}


def test_port_within_timing_noise_does_not_win():
    rows = [Row("0000", 100, 1.00, 0.97), Row("0001", 1000, 2.00, 1.95)]
    assert choose_cutoff(rows) == (0, True)
    assert choose_cutoff([Row("0000", 100, 1.00, 0.50)]) == (0, False)


def test_complex_nan_does_not_hide_a_difference():
    assert compare(np.array([complex(1, np.nan)]), np.array([complex(999, np.nan)])) != []
    assert compare(np.array([complex(1, np.nan)]), np.array([complex(1, np.nan)])) == []


def test_masked_arrays_compare_their_masks():
    a = np.ma.array([1.0, 2.0, 3.0], mask=[0, 1, 0])
    assert compare(a, a.copy()) == []
    assert compare(a, np.ma.array([1.0, 2.0, 3.0], mask=[0, 0, 1])) != []
    assert compare(a, np.array([1.0, 2.0, 3.0])) != []


def test_missing_dates_and_structured_floats_compare_by_value():
    dates = np.array(["2020-01-01", "NaT"], dtype="datetime64[D]")
    assert compare(dates, dates.copy()) == []
    table = np.zeros(3, dtype=[("x", "f8"), ("n", "i4")])
    close = table.copy()
    close["x"] += 1e-13
    assert compare(table, close) == []
    assert compare(table, np.ones(3, dtype=table.dtype)) != []


def test_objects_with_cycles_slots_and_call_compare_by_content():
    class Node:
        def __init__(self):
            self.kids, self.parent = [], None

    def tree():
        root = Node()
        child = Node()
        child.parent = root
        root.kids.append(child)
        return root

    assert compare(tree(), tree()) == []

    class Gain:
        __slots__ = ("factor",)

        def __init__(self, factor):
            self.factor = factor

        def __call__(self, x):
            return x * self.factor

    assert compare(Gain(2.0), Gain(2.0)) == []
    assert compare(Gain(2.0), Gain(3.0)) != []


@needs_recording
def test_decorated_and_generator_targets_are_refused(project):
    core = project.root / "mathlib" / "core.py"
    core.write_text(
        core.read_text()
        + "\n\nimport functools\n\n\ndef nonneg(fn):\n    @functools.wraps(fn)\n    def inner(x):\n        return fn(np.clip(x, 0, None))\n    return inner\n\n\n"
        "@nonneg\ndef root(x):\n    return np.sqrt(x)\n\n\ndef stream(x):\n    yield x\n"
    )
    decorated = project.run("record", "mathlib.core:root", "--", sys.executable, "main.py")
    assert decorated.returncode == 2 and "wrapped by a decorator" in decorated.stderr
    generator = project.run("record", "mathlib.core:stream", "--", sys.executable, "main.py")
    assert generator.returncode == 2 and "generator" in generator.stderr


@needs_recording
def test_memorizing_port_is_caught_for_fortran_ordered_inputs(project):
    (project.root / "mathlib" / "core.py").write_text(
        "import numpy as np\n\n\ndef energy(x, k):\n    out = np.empty_like(x)\n    for i in range(x.shape[0]):\n        out[i] = x[i] * x[i] * k\n    return out\n"
    )
    (project.root / "main.py").write_text(
        "import numpy as np\nfrom mathlib.core import energy\n\nrng = np.random.default_rng(0)\nfor n in (4, 16, 64):\n    energy(rng.normal(size=(8, n)).T, 0.5)\n"
    )
    project.run("record", "mathlib.core:energy", "--", sys.executable, "main.py", check=True)
    project.write_port("mathlib_core_energy", """
        import pathlib, pickle
        import numpy as np
        _memo = {}
        for path in pathlib.Path(".cuda-anything/targets/mathlib_core_energy/cases").glob("*.pkl"):
            case = pickle.loads(path.read_bytes())
            _memo[pickle.loads(case["args"])["x"].tobytes()] = pickle.loads(case["ret"])
        def energy(x, k):
            return _memo.get(x.tobytes(), np.full(x.shape, -1.0)).copy()
    """)
    done = project.run("verify", "mathlib.core:energy", "--json")
    report = json.loads(done.stdout)
    assert done.returncode == 1
    assert report["passed"] == 3 and report["fresh_inputs_run"] == 3 and report["fresh_inputs_passed"] == 0


@needs_recording
def test_classmethod_targets_verify(project):
    (project.root / "mathlib" / "core.py").write_text(
        "import numpy as np\n\n\nclass Grid:\n    scale = 2.0\n\n    @classmethod\n    def blend(cls, a, b):\n"
        "        out = np.empty_like(a)\n        for i in range(a.shape[0]):\n            out[i] = (a[i] + b[i]) * cls.scale\n        return out\n"
    )
    (project.root / "main.py").write_text(
        "import numpy as np\nfrom mathlib.core import Grid\n\nrng = np.random.default_rng(0)\nfor n in (4, 16, 64):\n    Grid.blend(rng.normal(size=n), rng.normal(size=n))\n"
    )
    project.run("record", "mathlib.core:Grid.blend", "--", sys.executable, "main.py", check=True)
    project.run("port", "mathlib.core:Grid.blend", check=True)
    stub = (project.root / "cuda_ports" / "mathlib_core_Grid_blend.py").read_text()
    assert "def blend(cls, a, b)" in stub
    project.write_port("mathlib_core_Grid_blend", """
        def blend(cls, a, b):
            return (a + b) * cls.scale
    """)
    done = project.run("verify", "mathlib.core:Grid.blend")
    assert done.returncode == 0 and "MATCH" in done.stdout


@needs_recording
def test_verify_says_when_no_fresh_input_could_be_built(project):
    (project.root / "mathlib" / "core.py").write_text("def decay(n, rate):\n    total = 0.0\n    for i in range(n):\n        total += rate ** i\n    return total\n")
    (project.root / "main.py").write_text("from mathlib.core import decay\n\nfor n in (10, 100, 1000):\n    decay(n, 0.9)\n")
    project.run("record", "mathlib.core:decay", "--", sys.executable, "main.py", check=True)
    project.write_port("mathlib_core_decay", """
        def decay(n, rate):
            return (1 - rate ** n) / (1 - rate)
    """)
    done = project.run("verify", "mathlib.core:decay", "--rtol", "1e-9")
    assert "no fresh inputs could be built" in done.stdout


@needs_recording
def test_app_says_when_no_call_reached_a_port(project, good_port):
    target, slug = "mathlib.core:pairwise", "mathlib_core_pairwise"
    project.record(target)
    project.write_port(slug, good_port)
    project.run("verify", target, check=True)
    project.run("bench", target, "--budget", "0.05", check=True)
    project.run("enable", target, check=True)
    no_gpu = project.run("app", "--runs", "1", "--", sys.executable, "main.py", env={"CUDA_ANYTHING_FORCE_DEVICE": "0"})
    assert no_gpu.returncode == 1
    assert "No call reached a port" in no_gpu.stdout and "no GPU on this machine" in no_gpu.stdout
    (project.root / "plain.py").write_text("from mathlib.core import pairwise\nimport numpy as np\npairwise(np.ones((4, 4)), np.ones((2, 4)))\n")
    never = project.run("app", "--runs", "1", "--", sys.executable, "plain.py", env=FORCE)
    assert "never called `cuda_anything.activate()`" in never.stdout


@pytest.mark.parametrize(("calls", "ported_seconds", "expected_code", "saved"), [
    ([None, 2], 0.5, 1, False),
    ([2, 0], 0.5, 1, False),
    ([0, 0], 0.5, 1, False),
    ([2, 3], 0.5, 0, True),
    ([2, 3], 2.0, 1, True),
])
def test_only_dispatched_repetitions_update_app_evidence(tmp_path, monkeypatch, capsys, calls, ported_seconds, expected_code, saved):
    from cuda_anything import cli

    path = tmp_path / "cuda-anything.lock"
    path.write_text(json.dumps({"ports": {"demo": {}}, "app": {"speedup": 7.92}}))
    original = path.read_bytes()
    statuses = iter(None if n is None else (n, []) for n in calls)
    def run_once(command, root, ports_on):
        if ports_on:
            return ported_seconds, 0, b"ok", next(statuses)
        return 1.0, 0, b"ok", None

    monkeypatch.setattr(cli, "_run_once", run_once)
    assert cli.main(["--root", str(tmp_path), "app", "--runs", "2", "--json", "--", "demo"]) == expected_code
    assert json.loads(capsys.readouterr().out)["port_calls"] == calls
    if saved:
        assert json.loads(path.read_text())["app"]["speedup"] == 1.0 / ported_seconds
    else:
        assert path.read_bytes() == original


def test_device_report_requires_available_mps(monkeypatch):
    from cuda_anything import devices

    monkeypatch.setattr(devices, "_cached", None)
    monkeypatch.delenv("CUDA_ANYTHING_FORCE_DEVICE", raising=False)
    monkeypatch.setattr(devices.shutil, "which", lambda _: None)
    monkeypatch.setattr(devices, "_smi", lambda: None)
    monkeypatch.setattr(devices, "_apple_silicon", lambda: True)
    monkeypatch.setattr(devices, "_libraries", lambda: {"torch": "test"})
    monkeypatch.setattr(devices, "_mps_expected", lambda: True)
    monkeypatch.setattr(devices, "_apple_chip", lambda: "fixture")
    calls = []

    def probe():
        calls.append(True)
        return len(calls) == 2

    monkeypatch.setattr(devices, "_mps_available", probe)
    assert devices.usable()
    assert calls == []
    assert devices.describe()["mps"] is False
    assert devices.describe()["mps"] is False
    assert len(calls) == 1
    assert devices.describe(refresh=True)["mps"] is True


@needs_recording
def test_app_refuses_to_time_a_program_that_fails(project, good_port):
    target, slug = "mathlib.core:pairwise", "mathlib_core_pairwise"
    project.record(target)
    project.write_port(slug, good_port)
    env = {"CUDA_ANYTHING_FORCE_DEVICE": "1"}
    project.run("verify", target, env=env, check=True)
    project.run("bench", target, env=env, check=True)
    project.run("enable", target, env=env, check=True)
    (project.root / "broken.py").write_text("raise SystemExit('missing input file')\n")
    done = project.run("app", "--", sys.executable, "broken.py", env=env)
    assert done.returncode == 1 and "nothing was timed" in done.stderr and "missing input file" in done.stderr
    assert "app" not in json.loads((project.root / "cuda-anything.lock").read_text())


def test_port_changes_clear_only_the_whole_program_timing(tmp_path, monkeypatch):
    from cuda_anything import cli, lock
    from cuda_anything.targets import resolve

    (tmp_path / "demo.py").write_text("def first(x): return x\ndef second(x): return x\n")
    from cuda_anything.compare import Tolerance
    monkeypatch.setattr(cli, "code_fingerprint", lambda target: target.slug)
    for name in ("first", "second"):
        target = resolve("demo:" + name, tmp_path)
        target.state_dir.mkdir(parents=True)
        verified = cli.fingerprint(target, [], Tolerance())
        (target.state_dir / "verify.json").write_text(json.dumps({"ok": True, "fingerprint": verified}))
        (target.state_dir / "bench.json").write_text(json.dumps({"port_wins_somewhere": True, "input_fingerprint": cli.input_digest(target, []).hexdigest()}))

    def command(*args):
        assert cli.main(["--root", str(tmp_path), *args]) == 0

    def save_timing():
        data = lock.read(tmp_path)
        data["app"] = {"original_seconds": 2, "ported_seconds": 1, "speedup": 2}
        lock.write(tmp_path, data)

    command("enable", "demo:first")
    save_timing()
    command("enable", "demo:first")
    command("disable", "demo:second")
    assert lock.read(tmp_path)["app"]["speedup"] == 2

    command("enable", "demo:second")
    assert "app" not in lock.read(tmp_path)
    save_timing()
    bench = resolve("demo:second", tmp_path).state_dir / "bench.json"
    bench.write_text(json.dumps({**json.loads(bench.read_text()), "min_bytes": 100}))
    command("enable", "demo:second")
    assert "app" not in lock.read(tmp_path)

    save_timing()
    command("disable", "demo:first")
    assert list(lock.read(tmp_path)["ports"]) == ["demo_second"]
    out = tmp_path / "report"
    command("report", "--out", str(out))
    assert "Whole program" not in (out / "cuda-anything-report.md").read_text()
    assert "whole program" not in (out / "cuda-anything-card.svg").read_text()

def test_enable_requires_timing_for_the_current_port(tmp_path, capsys):
    from cuda_anything import cli
    from cuda_anything.compare import Tolerance
    from cuda_anything.targets import resolve

    (tmp_path / "demo.py").write_text("def work(x): return x")
    target = resolve("demo:work", tmp_path)
    target.port_file.parent.mkdir(exist_ok=True)
    target.port_file.write_text("def work(x): return x")
    target.state_dir.mkdir(parents=True)
    bench = target.state_dir / "bench.json"
    bench.write_text(json.dumps({"port_wins_somewhere": True, "input_fingerprint": cli.input_digest(target, []).hexdigest()}))

    target.port_file.write_text("def work(x): return x.copy()")
    verified = cli.fingerprint(target, [], Tolerance())
    (target.state_dir / "verify.json").write_text(json.dumps({"ok": True, "fingerprint": verified}))
    assert cli.main(["--root", str(tmp_path), "enable", target.spec]) == 1
    assert "Run bench again" in capsys.readouterr().err
    assert not (tmp_path / "cuda-anything.lock").exists()
