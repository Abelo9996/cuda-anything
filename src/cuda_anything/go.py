"""`cuda-anything go`: drive a coding agent through the whole loop.

The agent is any command that reads a prompt on standard input and edits files
in the working directory. cuda-anything stays the judge: it records, verifies,
benchmarks and enables. The agent only ever writes the port.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from . import devices
from .bench import bench as run_bench
from .bench import save as save_bench
from .cases import load_cases
from .compare import Tolerance
from .runner import run_with_probe
from .scan import rank
from .targets import STATE_DIR, Target, TargetError, function_source, resolve
from .verify import fresh_note
from .verify import save as save_verify
from .verify import verify as run_verify

PROMPT = """You are porting one Python function to the GPU. Work only in this directory.

Write the port in `{port_file}`. The file already exists with the right signature.
Do not edit any other file. Do not edit the original function. Do not read anything under `.cuda-anything/`.

GPU on this machine: {device}
GPU libraries installed: {libraries}

{task}
"""

FEEDBACK = """
## Round {round}: your last port was rejected

{reason}

Fix `{port_file}`. Do not loosen tolerances and do not special-case the recorded inputs.
"""


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def verify_text(report) -> str:
    lines = [f"replayed {report.passed}/{report.cases} recorded call(s)" + (f", {report.fresh_passed}/{report.fresh_run} fresh input(s)" if report.fresh_run else "")]
    if report.stats.floats:
        lines.append(f"largest float error: {report.stats.max_abs:.3g} absolute, {report.stats.max_rel:.3g} relative, over {report.stats.floats} values")
    for failure in report.failures[:5]:
        lines.append(f"\n  case {failure.case} ({failure.kind})")
        if failure.error:
            lines.append(f"    {failure.error}")
        lines.extend(f"    {diff}" for diff in failure.diffs[:3])
    if len(report.failures) > 5:
        lines.append(f"\n  ... {len(report.failures) - 5} more failing case(s)")
    note = fresh_note(report)
    if note:
        lines.append(note)
    return "\n".join(lines)


def pick_target(command: list, root: Path, say) -> str:
    out = root / STATE_DIR / "profile"
    shutil.rmtree(out, ignore_errors=True)
    run_with_probe(command, root, "profile", out)
    candidates, _ = rank(out, root)
    if not candidates:
        raise TargetError("the scan found no function of this project to port")
    # Prefer a function whose calls are long enough to be worth a trip to the GPU.
    best = next((c for c in candidates if not c.hint), None) or next((c for c in candidates if "tiny calls" not in c.hint), candidates[0])
    say(f"scan: {best.spec} takes {best.share:.0%} of the run ({best.calls} calls)")
    if best.inside and best.inside[-1].seconds >= 0.8 * best.seconds:
        # The project function is a thin caller. The work is inside an installed package.
        inner = best.inside[-1]
        say(f"scan: most of that is inside an installed package, in {inner.spec} ({inner.share:.0%} of the run)")
        return inner.spec
    return best.spec


def agent_argv(agent: str, windows: bool = os.name == "nt") -> list:
    """Split the --agent string into a program and its arguments."""
    if not windows:
        return shlex.split(agent)
    # POSIX splitting eats the backslashes of a Windows path, so keep them and only strip the quotes.
    parts = shlex.split(agent, posix=False)
    return [part[1:-1] if len(part) >= 2 and part[0] == part[-1] and part[0] in "\"'" else part for part in parts]


def run_agent(agent: str, prompt: str, root: Path, log: Path, timeout: int) -> tuple:
    started = time.perf_counter()
    try:
        argv = agent_argv(agent)
        if not argv:
            raise FileNotFoundError(agent)
        if os.name == "nt":
            # Agents installed with npm are .cmd files, which Windows only finds when the full name is given.
            argv[0] = shutil.which(argv[0]) or argv[0]
        done = subprocess.run(argv, input=prompt, cwd=root, capture_output=True, timeout=timeout, encoding="utf-8", errors="replace")
        code, output = done.returncode, done.stdout + done.stderr
    except subprocess.TimeoutExpired:
        code, output = 124, f"the agent did not finish within {timeout} seconds"
    except (OSError, ValueError) as error:
        detail = "" if isinstance(error, FileNotFoundError) else f" ({error})"
        code, output = 127, f"agent command not found: {agent}{detail}"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(output, encoding="utf-8")
    return code, time.perf_counter() - started


def go(root: Path, command: list, agent: str, target_spec, rounds: int, agent_timeout: int, tol: Tolerance, cli_main, say=print) -> int:
    """Returns 0 when a port was verified, found faster and switched on."""
    root = Path(root).resolve()
    base = ["--root", str(root)]
    if not target_spec:
        target_spec = pick_target(command, root, say)
    target: Target = resolve(target_spec, root)

    if not load_cases(target.cases_dir):
        if cli_main(base + ["record", target.spec, "--", *command]) != 0:
            return 1
    if not target.port_file.is_file():
        if cli_main(base + ["port", target.spec]) != 0:
            return 1
    stub = _hash(target.port_file)
    original = function_source(target.file, target.qualname)
    info = devices.describe()
    libraries = ", ".join(f"{name} {version}" for name, version in info["libraries"].items()) or "none found"
    prompt = PROMPT.format(
        port_file=target.port_file.relative_to(root).as_posix(),
        device=info.get("name") or "none detected",
        libraries=libraries,
        task=target.task_file.read_text(encoding="utf-8") if target.task_file.is_file() else "",
    )

    feedback = ""
    for number in range(1, rounds + 1):
        say(f"\nround {number}/{rounds}: asking the agent ({agent})")
        log = root / STATE_DIR / "agent" / f"{target.slug}-round-{number}.log"
        code, seconds = run_agent(agent, prompt + feedback, root, log, agent_timeout)
        say(f"  agent finished in {seconds:.0f} s with exit code {code} (log: {log.relative_to(root).as_posix()})")
        if code == 127:
            say(f"  {log.read_text(encoding='utf-8').strip()}")
            return 1
        if function_source(target.file, target.qualname) != original:
            say("  The agent changed the original function. That is not allowed: restore it and run again.")
            return 1
        port_file = target.port_file.relative_to(root).as_posix()
        if _hash(target.port_file) == stub:
            reason = "The port file was not changed. Write the implementation into it."
            say("  the port file was not changed")
            feedback = FEEDBACK.format(round=number, reason=reason, port_file=port_file)
            continue
        try:
            report = run_verify(target, tol)
        except Exception as error:  # a port that cannot even be imported is feedback too
            reason = f"`cuda-anything verify` could not run the port: {type(error).__name__}: {error}"
            say(f"  verify could not run the port: {type(error).__name__}: {error}")
            feedback = FEEDBACK.format(round=number, reason=reason, port_file=port_file)
            continue
        save_verify(target, report)
        text = verify_text(report)
        say("  verify: " + ("MATCH" if report.ok else "MISMATCH") + "\n" + "\n".join("    " + line for line in text.splitlines()))
        if not report.ok:
            feedback = FEEDBACK.format(round=number, reason="`cuda-anything verify` says MISMATCH:\n\n" + text, port_file=port_file)
            continue
        benched = run_bench(target)
        save_bench(target, benched)
        if benched.never:
            summary = f"original {benched.original_total:.3g} s, port {benched.port_total:.3g} s over {len(benched.rows)} recorded calls"
            say(f"  bench: the port matches but no size cutoff saved the required 10% of total recorded time ({summary})")
            feedback = FEEDBACK.format(
                round=number,
                reason=f"The port gives the right answers but no size cutoff saved the required 10% of total recorded time ({summary}, transfers included). "
                "Reduce the number of device calls and transfers, or say that this function is not worth porting.",
                port_file=port_file,
            )
            continue
        say(f"  bench: {benched.speedup_dispatched:.2f}x on the function")
        enable = base + ["enable", target.spec]
        if tol.rtol is not None:
            enable.extend(["--rtol", str(tol.rtol)])
        if tol.atol is not None:
            enable.extend(["--atol", str(tol.atol)])
        if cli_main(enable) != 0:
            return 1
        cli_main(base + ["app", "--", *command])
        cli_main(base + ["report"])
        return 0

    say(f"\nNo port passed within {rounds} round(s). Nothing was enabled. The original still runs.")
    return 1
