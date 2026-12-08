"""Fresh inputs for functions that reject plainly shuffled data."""

import json
import sys

import numpy as np

from conftest import needs_recording
from cuda_anything.verify import _vary

SPREAD = '''
import numpy as np


def spread(d):
    """Needs a symmetric matrix, the way a distance matrix is."""
    if not np.allclose(d, d.T):
        raise ValueError("array must be symmetric")
    return np.sqrt(d).sum(axis=0)


def area(t, y):
    """Needs increasing sample times."""
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must increase")
    return float(((y[1:] + y[:-1]) / 2 * np.diff(t)).sum())
'''

MAIN = '''
import numpy as np

from mathlib.core import area, spread

rng = np.random.default_rng(0)
for n in (6, 20, 40):
    x = rng.normal(size=(n, 2))
    spread(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    t = np.cumsum(rng.uniform(0.1, 1.0, size=n))
    area(t, np.sin(t))
'''


def setup(project):
    (project.root / "mathlib" / "core.py").write_text(SPREAD)
    (project.root / "main.py").write_text(MAIN)


@needs_recording
def test_symmetric_inputs_get_fresh_data_by_reordering(project):
    setup(project)
    project.record("mathlib.core:spread")
    project.write_port("mathlib_core_spread", """
        import numpy as np

        def spread(d):
            if not np.allclose(d, d.T):
                raise ValueError("array must be symmetric")
            return np.sqrt(d).sum(axis=1)
    """)
    done = project.run("verify", "mathlib.core:spread", "--json")
    report = json.loads(done.stdout)
    assert done.returncode == 0 and report["fresh_inputs_passed"] == 3
    assert report["fresh_inputs_how"] == {"reorder": 3}
    assert "rows and columns together" in project.run("verify", "mathlib.core:spread").stdout


@needs_recording
def test_memorizing_port_is_caught_when_shuffling_is_rejected(project):
    setup(project)
    project.record("mathlib.core:spread")
    project.write_port("mathlib_core_spread", """
        import pickle, pathlib
        _answers = {}
        for path in pathlib.Path(".cuda-anything/targets/mathlib_core_spread/cases").glob("*.pkl"):
            case = pickle.loads(path.read_bytes())
            _answers[pickle.loads(case["args"])["d"].shape] = pickle.loads(case["ret"])
        def spread(d):
            return _answers[d.shape].copy()
    """)
    done = project.run("verify", "mathlib.core:spread", "--json")
    report = json.loads(done.stdout)
    assert done.returncode == 1 and report["passed"] == 3
    assert report["fresh_inputs_run"] == 3 and report["fresh_inputs_passed"] == 0


@needs_recording
def test_sorted_inputs_get_fresh_data_by_rescaling(project):
    setup(project)
    project.record("mathlib.core:area")
    project.write_port("mathlib_core_area", """
        import numpy as np

        def area(t, y):
            if np.any(np.diff(t) <= 0):
                raise ValueError("t must increase")
            return float(np.dot((y[1:] + y[:-1]) / 2, np.diff(t)))
    """)
    done = project.run("verify", "mathlib.core:area", "--json", "--rtol", "1e-9")
    report = json.loads(done.stdout)
    assert done.returncode == 0, done.stdout + done.stderr
    assert report["fresh_inputs_how"] == {"rescale": 3} and report["fresh_inputs_passed"] == 3


def test_reordering_keeps_a_symmetric_matrix_symmetric():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 7))
    a = a + a.T
    np.fill_diagonal(a, 0)
    before = a.copy()
    assert _vary(a, np.random.default_rng(1), "reorder")
    assert np.array_equal(a, a.T) and not np.array_equal(a, before)
    assert np.all(np.diag(a) == 0) and np.allclose(np.sort(a.ravel()), np.sort(before.ravel()))
    ints = np.arange(5)
    assert not _vary(ints, np.random.default_rng(1), "rescale") and np.array_equal(ints, np.arange(5))


def test_suggested_commands_quote_paths_with_spaces():
    from cuda_anything.cli import shown_command

    shown = shown_command(["/opt/my tools/python", "run.py"])
    assert shown in ("'/opt/my tools/python' run.py", '"/opt/my tools/python" run.py')


def test_programs_are_looked_up_on_path_on_windows(monkeypatch):
    import types

    from cuda_anything import runner

    assert runner.launchable(["python", "run.py"]) == ["python", "run.py"] or runner.os.name == "nt"
    monkeypatch.setattr(runner, "os", types.SimpleNamespace(name="nt"))
    monkeypatch.setattr(runner.shutil, "which", lambda name: r"C:\project\venv\Scripts\python.exe" if name == "python" else None)
    assert runner.launchable(["python", "run.py"]) == [r"C:\project\venv\Scripts\python.exe", "run.py"]
    assert runner.launchable(["missing", "x"]) == ["missing", "x"]
