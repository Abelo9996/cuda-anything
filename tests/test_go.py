"""`cuda-anything go` with scripted agents: the loop, the feedback, and the guard rails."""

import json
import os
import shlex
import subprocess
import sys
import textwrap

from conftest import needs_recording

pytestmark = needs_recording

FORCE = {"CUDA_ANYTHING_FORCE_DEVICE": "1"}
PORT = "cuda_ports/mathlib_core_pairwise.py"

GOOD = "import numpy as np\n\n\ndef pairwise(a, b):\n    diff = a[:, None, :] - b[None, :, :]\n    return (diff * diff).sum(axis=2)\n"
WRONG_DTYPE = GOOD.replace("return (diff * diff).sum(axis=2)", "return (diff * diff).sum(axis=2).astype(np.float32)")


def write_agent(project, body: str) -> str:
    """A stand-in for a coding agent: reads the prompt on stdin, edits files."""
    script = project.root / "fixture agent.py"
    script.write_text(
        "import pathlib, sys\nprompt = sys.stdin.read()\nrounds = pathlib.Path('agent-rounds.txt')\n"
        "n = int(rounds.read_text()) + 1 if rounds.exists() else 1\nrounds.write_text(str(n))\n"
        "pathlib.Path(f'prompt-{n}.txt').write_text(prompt)\n" + textwrap.dedent(body)
    )
    argv = [sys.executable, script.name]
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def test_go_feeds_the_failure_back_and_enables_the_second_attempt(project):
    agent = write_agent(project, f"""
        port = pathlib.Path({PORT!r})
        port.write_text({WRONG_DTYPE!r} if n == 1 else {GOOD!r})
    """)
    done = project.run("go", "--agent", agent, "--rtol", "1e-9", "--atol", "0", "--", sys.executable, "main.py", env=FORCE)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (project.root / "agent-rounds.txt").read_text() == "2"
    first, second = (project.root / "prompt-1.txt").read_text(), (project.root / "prompt-2.txt").read_text()
    assert "Write the port in `cuda_ports/mathlib_core_pairwise.py`" in first and "def pairwise(a, b):" in first
    assert "MISMATCH" in second and "dtype differs" in second
    lock = json.loads((project.root / "cuda-anything.lock").read_text())
    assert "mathlib_core_pairwise" in lock["ports"] and "app" in lock
    assert lock["ports"]["mathlib_core_pairwise"]["tolerance"] == {"rtol": 1e-9, "atol": 0.0}
    assert "scan: mathlib/core.py:pairwise" in done.stdout
    assert (project.root / "cuda-anything-card.svg").is_file()


def test_go_gives_up_honestly_when_no_attempt_passes(project):
    agent = write_agent(project, f"""
        pathlib.Path({PORT!r}).write_text({WRONG_DTYPE!r})
    """)
    done = project.run("go", "mathlib.core:pairwise", "--agent", agent, "--rounds", "2", "--", sys.executable, "main.py", env=FORCE)
    assert done.returncode == 1
    assert "Nothing was enabled" in done.stdout
    assert not (project.root / "cuda-anything.lock").exists()


def test_go_stops_when_the_agent_edits_the_original(project):
    agent = write_agent(project, f"""
        core = pathlib.Path('mathlib/core.py')
        core.write_text(core.read_text().replace('(diff * diff).sum(axis=1)', '(diff * diff).sum(axis=1) * 1.0'))
        pathlib.Path({PORT!r}).write_text({GOOD!r})
    """)
    done = project.run("go", "mathlib.core:pairwise", "--agent", agent, "--", sys.executable, "main.py", env=FORCE)
    assert done.returncode == 1
    assert "changed the original function" in done.stdout
    assert not (project.root / "cuda-anything.lock").exists()


def test_go_reports_a_missing_agent_command(project):
    done = project.run("go", "mathlib.core:pairwise", "--agent", "no-such-agent-command", "--", sys.executable, "main.py", env=FORCE)
    assert done.returncode == 1 and "agent command not found" in done.stdout


def test_agent_command_is_split_for_the_platform():
    from cuda_anything.go import agent_argv

    assert agent_argv("claude -p --permission-mode acceptEdits", windows=False) == ["claude", "-p", "--permission-mode", "acceptEdits"]
    assert agent_argv("'/opt/my tools/agent' --fast", windows=False) == ["/opt/my tools/agent", "--fast"]
    # Windows paths keep their backslashes, quoted or not.
    assert agent_argv(r"C:\Python313\python.exe agent.py", windows=True) == [r"C:\Python313\python.exe", "agent.py"]
    assert agent_argv(r'"C:\Program Files\Python313\python.exe" "fixture agent.py"', windows=True) == [r"C:\Program Files\Python313\python.exe", "fixture agent.py"]
    assert agent_argv("claude -p 'two words'", windows=True) == ["claude", "-p", "two words"]


def test_go_reads_a_source_file_that_is_not_ascii(project):
    core = project.root / "mathlib" / "core.py"
    core.write_text(core.read_text(encoding="utf-8").replace("one row at a time.", "one row at a time. \u00b5m, \u2264 1e-9."), encoding="utf-8")
    agent = write_agent(project, f"""
        pathlib.Path({PORT!r}).write_text({GOOD!r})
    """)
    done = project.run("go", "mathlib.core:pairwise", "--agent", agent, "--", sys.executable, "main.py", env=FORCE)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "\u00b5m" in (project.root / "cuda_ports" / "mathlib_core_pairwise.TASK.md").read_text(encoding="utf-8")


def test_go_ports_a_function_inside_an_installed_package(project):
    package = project.root / "site-packages" / "fakelib"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "core.py").write_text(
        "import time\n\nimport numpy as np\n\n\ndef fit(x):\n    return _solve(x)\n\n\n"
        "def _solve(x):\n    time.sleep(0.2)  # stands in for slow work\n    return np.sort(x) * 2.0\n"
    )
    # Keep first-use NumPy imports and input generation outside the function being profiled.
    (project.root / "main.py").write_text(
        "import cuda_anything\n\ncuda_anything.activate()\n\nimport numpy as np\n\nfrom fakelib.core import fit\n\n\n"
        "rng = np.random.default_rng(0)\ninputs = [rng.normal(size=n) for n in (50, 500, 5000)]\n\n\n"
        "def work():\n    return sum(float(fit(x).sum()) for x in inputs)\n\n\nprint(f'{work():.6f}')\n"
    )
    agent = write_agent(project, """
        import re
        port = pathlib.Path(re.search(r"Write the port in `([^`]+)`", prompt).group(1))
        port.write_text("import numpy as np\\n\\n\\ndef _solve(x):\\n    return np.sort(x) * 2.0\\n")
    """)
    env = dict(FORCE, PYTHONPATH=str(project.root / "site-packages"))
    done = project.run("go", "--agent", agent, "--", sys.executable, "main.py", env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "inside an installed package, in fakelib.core:_solve" in done.stdout
    lock = json.loads((project.root / "cuda-anything.lock").read_text())
    assert [port["spec"] for port in lock["ports"].values()] == ["fakelib.core:_solve"]
