"""The whole loop through the real CLI: scan, record, port, verify, bench, enable, run, check."""

import json
import sys

from conftest import needs_recording

TARGET = "mathlib.core:pairwise"
SLUG = "mathlib_core_pairwise"
FORCE = {"CUDA_ANYTHING_FORCE_DEVICE": "1"}
NO_GPU = {"CUDA_ANYTHING_FORCE_DEVICE": "0"}

pytestmark = needs_recording


def test_scan_ranks_the_slow_function_first_and_flags_tiny_calls(project):
    done = project.run("scan", "--min-share", "0", "--", sys.executable, "main.py", check=True)
    scan = json.loads((project.root / ".cuda-anything" / "scan.json").read_text())
    assert scan[0]["spec"] == "mathlib/core.py:pairwise"
    tiny = next(item for item in scan if item["spec"].endswith(":tiny"))
    assert tiny["calls"] == 2000
    assert "cuda-anything record mathlib/core.py:pairwise" in done.stdout


def test_record_saves_real_calls(project):
    done = project.record(TARGET)
    assert "Saved 3 case(s) from 3 call(s)" in done.stdout
    assert len(list((project.root / ".cuda-anything" / "targets" / SLUG / "cases").glob("*.pkl"))) == 3


def test_record_of_a_function_that_never_runs_fails(project):
    (project.root / "mathlib" / "core.py").write_text((project.root / "mathlib" / "core.py").read_text() + "\n\ndef unused(x):\n    return x\n")
    done = project.run("record", "mathlib.core:unused", "--", sys.executable, "main.py")
    assert done.returncode == 1 and "never called" in done.stdout


def test_unknown_target_lists_what_exists(project):
    done = project.run("record", "mathlib.core:nope", "--", sys.executable, "main.py")
    assert done.returncode == 2 and "pairwise" in done.stderr


def test_full_loop_switches_the_port_in(project, good_port):
    project.record(TARGET)
    project.run("port", TARGET, check=True)
    assert "NotImplementedError" in (project.root / "cuda_ports" / f"{SLUG}.py").read_text()
    assert "def pairwise(a, b):" in (project.root / "cuda_ports" / f"{SLUG}.TASK.md").read_text()

    stub = project.run("verify", TARGET)
    assert stub.returncode == 1 and "MISMATCH" in stub.stdout

    project.write_port(SLUG, good_port)
    verified = project.run("verify", TARGET, "--json", check=True)
    report = json.loads(verified.stdout)
    assert report["ok"] and report["passed"] == 3 and report["fresh_inputs_passed"] == 3

    assert project.run("enable", TARGET).returncode == 1  # no bench yet
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    lock = json.loads((project.root / "cuda-anything.lock").read_text())
    assert lock["ports"][SLUG]["spec"] == TARGET

    before = project.python(env={"CUDA_ANYTHING_DISABLE": "1"}).stdout.splitlines()
    forced = project.python(env=FORCE).stdout.splitlines()
    no_gpu = project.python(env=NO_GPU).stdout.splitlines()
    assert before[1] == "GPU_CALLS 0" and no_gpu[1] == "GPU_CALLS 0"
    assert forced[1] != "GPU_CALLS 0"  # how many depends on the measured size cutoff
    assert abs(float(before[0]) - float(forced[0])) < 1e-6

    assert project.run("check").returncode == 0
    assert "ok" in project.run("status").stdout


def test_wrong_dtype_fails_verify(project):
    project.record(TARGET)
    project.write_port(SLUG, """
        import numpy as np
        def pairwise(a, b):
            diff = a[:, None, :] - b[None, :, :]
            return (diff * diff).sum(axis=2).astype(np.float32)
    """)
    done = project.run("verify", TARGET)
    assert done.returncode == 1 and "dtype differs" in done.stdout


def test_port_that_memorized_the_recorded_answers_is_caught_by_fresh_inputs(project):
    project.record(TARGET)
    project.write_port(SLUG, """
        import pickle, pathlib
        _answers = {}
        for path in pathlib.Path(".cuda-anything/targets/mathlib_core_pairwise/cases").glob("*.pkl"):
            case = pickle.loads(path.read_bytes())
            args = pickle.loads(case["args"])
            _answers[(args["a"].shape, args["b"].shape)] = pickle.loads(case["ret"])
        def pairwise(a, b):
            return _answers[(a.shape, b.shape)].copy()
    """)
    done = project.run("verify", TARGET, "--json")
    report = json.loads(done.stdout)
    assert done.returncode == 1
    assert report["passed"] == 3  # replay alone would have been fooled
    assert report["fresh_inputs_passed"] == 0
    assert {failure["kind"] for failure in report["failures"]} == {"fresh input"}


def test_in_place_effects_are_checked(project):
    target, slug = "mathlib.core:scale_inplace", "mathlib_core_scale_inplace"
    done = project.record(target)
    assert "change their arguments in place" in done.stdout
    project.write_port(slug, """
        def scale_inplace(x, factor):
            return None  # forgets to write the result back
    """)
    bad = project.run("verify", target)
    assert bad.returncode == 1 and "argument `x` after the call" in bad.stdout
    project.write_port(slug, """
        import numpy as np
        def scale_inplace(x, factor):
            np.multiply(x, factor, out=x)
    """)
    assert project.run("verify", target).returncode == 0


def test_editing_the_original_makes_the_port_stale(project, good_port):
    project.record(TARGET)
    project.write_port(SLUG, good_port)
    project.run("verify", TARGET, check=True)
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    core = project.root / "mathlib" / "core.py"
    core.write_text(core.read_text().replace("(diff * diff).sum(axis=1)", "np.abs(diff).sum(axis=1)"))
    done = project.run("check")
    assert done.returncode == 1 and "stale" in done.stdout
    assert project.run("enable", TARGET).returncode == 1


def test_slower_port_is_not_enabled(project):
    project.record(TARGET)
    project.write_port(SLUG, """
        import time
        import numpy as np
        def pairwise(a, b):
            time.sleep(0.05)
            diff = a[:, None, :] - b[None, :, :]
            return (diff * diff).sum(axis=2)
    """)
    project.run("verify", TARGET, check=True)
    bench = project.run("bench", TARGET, "--budget", "0.05")
    assert bench.returncode == 1 and "No size cutoff saved" in bench.stdout
    assert project.run("enable", TARGET).returncode == 1


def test_port_that_raises_at_run_time_falls_back_to_the_original(project, good_port):
    project.record(TARGET)
    flaky = good_port.replace("def pairwise(a, b):", "def pairwise(a, b):\n    import os\n    if os.path.exists('boom.txt'):\n        raise MemoryError('out of GPU memory')")
    project.write_port(SLUG, flaky)
    project.run("verify", TARGET, check=True)
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    expected = project.python(env={"CUDA_ANYTHING_DISABLE": "1"}).stdout.splitlines()[0]
    (project.root / "boom.txt").write_text("1")
    done = project.python(env=FORCE)
    assert done.stdout.splitlines()[0] == expected
    assert "Using the original" in done.stderr


def test_port_is_not_used_after_the_original_changes(project, good_port):
    project.record(TARGET)
    project.write_port(SLUG, good_port)
    project.run("verify", TARGET, check=True)
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    assert project.python(env=FORCE).stdout.splitlines()[1] != "GPU_CALLS 0"  # how many depends on the measured size cutoff
    core = project.root / "mathlib" / "core.py"
    core.write_text(core.read_text().replace("(diff * diff).sum(axis=1)", "np.abs(diff).sum(axis=1)"))
    assert project.python(env=FORCE).stdout.splitlines()[1] == "GPU_CALLS 0"


def test_check_works_in_a_clone_without_the_recorded_cases(project, good_port):
    import shutil

    project.record(TARGET)
    project.write_port(SLUG, good_port)
    project.run("verify", TARGET, check=True)
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    shutil.rmtree(project.root / ".cuda-anything")
    done = project.run("check")
    assert done.returncode == 0 and "evidence is current" in done.stdout
    assert project.python(env=FORCE).stdout.splitlines()[1] != "GPU_CALLS 0"  # how many depends on the measured size cutoff
    core = project.root / "mathlib" / "core.py"
    core.write_text(core.read_text().replace("(diff * diff).sum(axis=1)", "np.abs(diff).sum(axis=1)"))
    assert project.run("check").returncode == 1


def test_recording_stops_at_the_disk_budget(project):
    done = project.run("record", TARGET, "--max-gb", "0.00001", "--", sys.executable, "main.py")
    assert "disk budget reached" in done.stdout


def test_app_times_the_whole_program_both_ways(project, good_port):
    project.record(TARGET)
    project.write_port(SLUG, good_port)
    project.run("verify", TARGET, check=True)
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    done = project.run("app", "--runs", "1", "--json", "--", sys.executable, "main.py", env=FORCE)
    result = json.loads(done.stdout)
    assert len(result["original_seconds"]) == 1 and len(result["ported_seconds"]) == 1
    assert result["exit_codes"] == [0]


def test_line_endings_do_not_make_a_port_stale(project, good_port):
    project.record(TARGET)
    project.write_port(SLUG, good_port)
    project.run("verify", TARGET, check=True)
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    for path in (project.root / "cuda_ports" / f"{SLUG}.py", project.root / "mathlib" / "core.py"):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert project.run("check").returncode == 0
    assert project.python(env=FORCE).stdout.splitlines()[1] != "GPU_CALLS 0"  # how many depends on the measured size cutoff


def test_reports_preserve_program_output_comparison():
    from cuda_anything.card import card, markdown

    app = {"original_seconds": 2.0, "ported_seconds": 1.0, "speedup": 2.0}
    for result in (True, False, None):
        if result is None:
            app.pop("same_output")
        else:
            app["same_output"] = result
        for render in (card, markdown):
            report = render({"app": app})
            assert ("same output" in report) == (result is True)
            assert ("output differed between runs" in report) == (result is False)


def test_report_writes_a_card_and_a_table(project, good_port):
    project.record(TARGET)
    project.write_port(SLUG, good_port)
    project.run("verify", TARGET, check=True)
    project.run("bench", TARGET, "--budget", "0.05", check=True)
    project.run("enable", TARGET, check=True)
    project.run("app", "--runs", "1", "--", sys.executable, "main.py", env=FORCE)
    done = project.run("report", check=True)
    assert "| `mathlib.core:pairwise` |" in done.stdout and "Whole program" in done.stdout
    svg = (project.root / "cuda-anything-card.svg").read_text()
    assert "pairwise" in svg and "values match" in svg and "whole program" in svg


def test_scan_follows_the_time_into_an_installed_package(project):
    package = project.root / "site-packages" / "fakelib"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "core.py").write_text(
        "import functools\nimport time\n\n\ndef checked(function):\n    @functools.wraps(function)\n    def wrapper(*args):\n        return function(*args)\n    return wrapper\n\n\n"
        "@checked\ndef fit(n):\n    return _solve(n)\n\n\ndef _solve(n):\n    time.sleep(0.4)\n    return _norm(n)\n\n\ndef _norm(n):\n    time.sleep(0.05)\n    return n\n"
    )
    (project.root / "main.py").write_text(
        "import sys\nsys.path.insert(0, 'site-packages')\nfrom fakelib.core import fit\n\n\ndef work():\n    return fit(3)\n\n\nwork()\n"
    )
    done = project.run("scan", "--", sys.executable, "main.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "main.py:work" in done.stdout and "inside an installed package" in done.stdout
    assert "fakelib.core:fit" in done.stdout and "wrapped by a decorator" in done.stdout
    arrow = next(line for line in done.stdout.splitlines() if line.startswith("->"))
    assert "fakelib.core:_solve" in arrow
    assert "Next: cuda-anything record fakelib.core:_solve -- " in done.stdout


def test_scan_charges_generator_expressions_to_their_function(project):
    (project.root / "main.py").write_text(
        "import time\n\n\ndef work():\n    return sum(time.sleep(0.1) or 1 for _ in range(4))\n\n\ndef other():\n    time.sleep(0.05)\n\n\nwork()\nother()\n"
    )
    done = project.run("scan", "--", sys.executable, "main.py")
    assert done.returncode == 0, done.stdout + done.stderr
    scan = json.loads((project.root / ".cuda-anything" / "scan.json").read_text())
    assert scan[0]["spec"] == "main.py:work" and scan[0]["seconds"] > 0.35
