"""Command line for cuda-anything."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__, devices, lock
from .bench import bench as run_bench
from .bench import save as save_bench
from .cases import load_cases
from .compare import Tolerance
from .runner import launchable, run_with_probe
from .scan import rank
from .targets import PORTS_DIR, STATE_DIR, Target, TargetError, function_source, load_original, resolve
from .verify import code_fingerprint, fingerprint, fresh_note, input_digest, verification_fingerprint
from .verify import save as save_verify
from .verify import verify as run_verify

OK, FAIL, USAGE = 0, 1, 2


def _split(argv: list) -> tuple:
    if "--" in argv:
        index = argv.index("--")
        return argv[:index], argv[index + 1 :]
    return argv, []


def _size(nbytes: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if nbytes < 1000 or unit == "GB":
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1000
    return f"{nbytes:.1f} GB"


def _secs(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds * 1e6:.0f} us"


def _table(rows: list, header: list) -> str:
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(header)).rstrip(), "  ".join("-" * w for w in widths)]
    lines += ["  ".join(c.ljust(widths[i]) for i, c in enumerate(row)).rstrip() for row in rows]
    return "\n".join(lines)


def _target(args) -> Target:
    return resolve(args.target, Path(args.root))


def _tolerance(args) -> Tolerance:
    try:
        return Tolerance(rtol=getattr(args, "rtol", None), atol=getattr(args, "atol", None))
    except ValueError as error:
        raise TargetError(str(error)) from error


# --------------------------------------------------------------------------

def cmd_doctor(args, command) -> int:
    info = devices.describe(refresh=True)
    print(f"cuda-anything {__version__}, Python {sys.version.split()[0]}")
    kind = "NVIDIA CUDA" if info["cuda"] else ("Apple GPU through PyTorch" if info["mps"] else "none")
    print(f"GPU:         {kind}" + (f" ({info['name']})" if info.get("name") and kind != "none" else ""))
    if info.get("nvidia_smi"):
        print(f"nvidia-smi:  {info['nvidia_smi']}")
    for name in ("cupy", "numba", "torch"):
        print(f"{name + ':':12} {info['libraries'].get(name, 'not installed')}")
    print(f"recording:   {'ok' if hasattr(sys, 'monitoring') else 'needs Python 3.12+'}")
    if info["mps"] and not info["cuda"]:
        print("\nNo NVIDIA device here. Ports written with PyTorch can run on this Apple GPU.")
        print("Ports written with CuPy or Numba need an NVIDIA machine.")
    elif not info["cuda"]:
        print("\nNo GPU here. You can still scan, record and write ports on this machine.")
        print("verify and bench have to run where the GPU is.")
    return OK


def cmd_scan(args, command) -> int:
    if not command:
        print("usage: cuda-anything scan -- <the command that runs your program>", file=sys.stderr)
        return USAGE
    root = Path(args.root).resolve()
    out = root / STATE_DIR / "profile"
    shutil.rmtree(out, ignore_errors=True)
    code, wall = run_with_probe(command, root, "profile", out)
    candidates, total = rank(out, root)
    shown = [c for c in candidates if c.share >= args.min_share][: args.top]
    print()
    if not shown:
        print(f"No function of this project took at least {args.min_share:.0%} of the run ({wall:.1f} s wall).")
        print("Most of the time is outside your own code, or the run is too short to measure.")
        return FAIL
    rows = [[str(i + 1), c.spec, f"{c.share:.0%}", _secs(c.seconds), str(c.calls), _secs(c.per_call), c.hint] for i, c in enumerate(shown)]
    print(_table(rows, ["#", "target", "share", "time", "calls", "per call", "note"]))
    print(f"\nRun took {wall:.1f} s. 'time' is the function's own code plus the library calls it makes.")
    best = shown[0].spec
    inside = shown[0].inside
    if inside and inside[-1].seconds >= 0.5 * shown[0].seconds:
        print(f"\nMost of {shown[0].spec} is spent inside an installed package:")
        rows = [["", step.spec, f"{step.share:.0%}", _secs(step.seconds), str(step.calls), "" if step.portable else "wrapped by a decorator, cannot be ported"] for step in inside]
        rows[-1][0] = "->"
        print(_table(rows, ["", "target", "share", "time", "calls", "note"]))
        print("The arrow marks the last function that still holds most of the time. You can port it without forking the package.")
        best = inside[-1].spec
    print(f"Next: cuda-anything record {best} -- {shown_command(command)}")
    (root / STATE_DIR / "scan.json").write_text(json.dumps([{**c.__dict__, "inside": [step.__dict__ for step in c.inside]} for c in candidates[:50]], indent=2) + "\n")
    if code != 0:
        print(f"Note: the command exited with code {code}.")
    return OK


def cmd_record(args, command) -> int:
    if not command:
        print("usage: cuda-anything record <target> -- <the command that runs your program>", file=sys.stderr)
        return USAGE
    target = _target(args)
    load_original(target)  # refuses decorated functions, generators and async functions before any work is done
    out = target.state_dir
    if target.cases_dir.exists():
        shutil.rmtree(target.cases_dir)
    for stale in out.glob("record-*.json"):
        stale.unlink()
    env = {
        "CUDA_ANYTHING_TARGET_FILE": str(target.file),
        "CUDA_ANYTHING_TARGET_QUALNAME": target.qualname,
        "CUDA_ANYTHING_MAX_CASES": str(args.max_cases),
        "CUDA_ANYTHING_MAX_TOTAL_BYTES": str(int(args.max_gb * 1024**3)),
    }
    code, wall = run_with_probe(command, target.root, "record", out, env)
    summaries = [json.loads(p.read_text()) for p in out.glob("record-*.json")]
    calls = sum(s["calls"] for s in summaries)
    seconds = sum(s["seconds"] for s in summaries)
    cases = load_cases(target.cases_dir)
    print()
    if not summaries:
        print("The probe did not run. Recording needs Python 3.12+ and a command that starts Python.")
        return FAIL
    if calls == 0:
        print(f"`{target.spec}` was never called during this run. Check the target or use a run that reaches it.")
        return FAIL
    skipped: dict = {}
    for s in summaries:
        for why, n in s["skipped"].items():
            skipped[why] = skipped.get(why, 0) + n
    mutating = sum(1 for c in cases if c.mutates)
    (out / "target.json").write_text(
        json.dumps(
            {
                "spec": target.spec,
                "file": target.file.relative_to(target.root).as_posix() if target.file.is_relative_to(target.root) else target.file.name,
                "qualname": target.qualname,
                "calls_seen": calls,
                "seconds_in_function": seconds,
                "run_seconds": wall,
                "cases": len(cases),
                "command": command,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {len(cases)} case(s) from {calls} call(s) of {target.spec}.")
    print(f"The function took {_secs(seconds)} of a {wall:.1f} s run ({seconds / wall:.0%}).")
    if cases:
        sizes = sorted(c.nbytes for c in cases)
        on_disk = sum(c.path.stat().st_size for c in cases)
        print(f"Input sizes: {_size(sizes[0])} to {_size(sizes[-1])}. Cases take {_size(on_disk)} on disk.")
    if mutating:
        print(f"{mutating} case(s) change their arguments in place. The port must do the same.")
    for why, n in sorted(skipped.items()):
        print(f"Skipped {n}: {why}.")
    if not cases:
        print("Nothing could be saved, so there is nothing to verify against.")
        return FAIL
    print(f"Next: cuda-anything port {target.spec}")
    if code != 0:
        print(f"Note: the command exited with code {code}.")
    return OK


TASK = """# Port `{spec}` to the GPU

Write the port in `{port_file}`. Do not change the original.

## Contract

- Same function name (`{name}`) and same parameters as the original.
- Host data in, host data out. Callers pass NumPy arrays and expect NumPy arrays
  (or whatever the original returns) of the same dtype and shape. Copy to the
  GPU at the start and back at the end, inside the port.
- If the original changes an argument in place, the port must leave that
  argument in the same final state.
- Floats may differ within the tolerance. Integers, booleans, shapes, dtypes,
  NaN and infinity positions must match exactly.
- Keep the original's dtype. Do not drop float64 to float32 for speed.
- No answers copied from the recorded cases. Verification also runs inputs you
  have not seen.

## Loop

    cuda-anything verify {spec}     # must pass before anything else counts
    cuda-anything bench {spec}      # is it faster, and from what input size
    cuda-anything enable {spec}     # only after both

A failed verify prints the first differing value and where. Fix the port, not
the tolerance.

## Recorded behavior

{cases} real call(s) are saved in `{cases_dir}`.
{mutation_note}
"""

STUB = '''"""GPU port of {spec}. See {task_name} for the contract."""


def {name}{signature}:
    raise NotImplementedError("write the GPU port of {spec} here")
'''


def cmd_port(args, command) -> int:
    target = _target(args)
    cases = load_cases(target.cases_dir)
    if not cases:
        print(f"No recorded cases for {target.spec}. Run `cuda-anything record {target.spec} -- <command>` first.", file=sys.stderr)
        return FAIL
    target.port_file.parent.mkdir(parents=True, exist_ok=True)
    if target.port_file.exists() and not args.force:
        print(f"{target.port_file} already exists. Use --force to start over.", file=sys.stderr)
        return USAGE
    try:
        signature = str(inspect.signature(load_original(target)))
    except (TargetError, ValueError, TypeError) as error:
        print(f"cuda-anything: cannot read the original's signature: {error}", file=sys.stderr)
        return FAIL
    rel_port = target.port_file.relative_to(target.root)
    target.port_file.write_text(STUB.format(spec=target.spec, name=target.name, signature=signature, task_name=target.task_file.name), encoding="utf-8")
    mutating = sum(1 for c in cases if c.mutates)
    note = (
        f"{mutating} of them change their arguments in place." if mutating else "None of them change their arguments in place."
    )
    target.task_file.write_text(
        TASK.format(
            spec=target.spec,
            name=target.name,
            port_file=rel_port,
            cases=len(cases),
            cases_dir=target.cases_dir.relative_to(target.root),
            mutation_note=note,
        )
        + "\n## The original\n\n```python\n"
        + function_source(target.file, target.qualname)
        + "\n```\n"
    ,
        encoding="utf-8",
    )
    print(f"Wrote {rel_port} and {target.task_file.relative_to(target.root)}.")
    print(f"Next: write the port, then run `cuda-anything verify {target.spec}`.")
    return OK


def shown_command(command: list) -> str:
    """A command as the user would have to type it, with paths that hold spaces quoted."""
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def _print_verify(report) -> None:
    print(f"replayed {report.passed}/{report.cases} recorded call(s)" + (f", {report.fresh_passed}/{report.fresh_run} fresh input(s)" if report.fresh_run else ""))
    if report.stats.floats:
        print(f"largest float error: {report.stats.max_abs:.3g} absolute, {report.stats.max_rel:.3g} relative, over {report.stats.floats} values")
    for failure in report.failures[:5]:
        print(f"\n  case {failure.case} ({failure.kind})")
        if failure.error:
            print(f"    {failure.error}")
        for diff in failure.diffs[:3]:
            print(f"    {diff}")
    if len(report.failures) > 5:
        print(f"\n  ... {len(report.failures) - 5} more failing case(s)")
    note = fresh_note(report)
    if note:
        print(note)


def cmd_verify(args, command) -> int:
    tol = _tolerance(args)
    target = _target(args)
    try:
        report = run_verify(target, tol, fresh_inputs=not args.no_fresh)
    except TargetError as error:
        print(f"cuda-anything: {error}", file=sys.stderr)
        return FAIL
    except ImportError as error:
        print(f"cuda-anything: the port could not be imported: {error}", file=sys.stderr)
        print("If this machine has no NVIDIA GPU, run verify where the GPU is.", file=sys.stderr)
        return FAIL
    save_verify(target, report)
    if args.json:
        print(json.dumps(report.to_json(), indent=2))
        return OK if report.ok else FAIL
    if report.cases == 0:
        print(f"No recorded cases for {target.spec}. Nothing was verified.")
        return FAIL
    _print_verify(report)
    print()
    print("MATCH" if report.ok else "MISMATCH")
    if report.ok and not (report.device.get("cuda") or report.device.get("mps")):
        print("Note: no GPU was detected on this machine during this run.")
    elif report.ok:
        print(f"on {report.device.get('name')}")
    return OK if report.ok else FAIL


def cmd_bench(args, command) -> int:
    target = _target(args)
    try:
        report = run_bench(target, budget=args.budget)
    except (TargetError, ImportError) as error:
        print(f"cuda-anything: {error}", file=sys.stderr)
        return FAIL
    if not report.rows:
        print(f"No recorded cases for {target.spec}.")
        return FAIL
    save_bench(target, report)
    if args.json:
        print(json.dumps(report.to_json(), indent=2))
        return OK
    rows = sorted(report.rows, key=lambda r: r.nbytes)
    shown = rows if len(rows) <= 12 else rows[:: max(1, len(rows) // 12)]
    print(_table([[r.case, _size(r.nbytes), _secs(r.original), _secs(r.port), f"{r.speedup:.2f}x"] for r in shown], ["case", "input", "original", "port", "speedup"]))
    print(f"\nfirst port call: {_secs(report.cold_seconds)} (includes one-time setup)")
    print(f"all {len(rows)} benched case(s): original {_secs(report.original_total)}, port {_secs(report.port_total)}, {report.speedup_all:.2f}x")
    if report.never:
        print("No size cutoff saved the required 10% of total recorded time. The port will stay disabled.")
        return FAIL
    policy = f"use the port from {_size(report.min_bytes)} of input upward" if report.min_bytes else "use the port for all recorded inputs"
    print(f"Best dispatch policy: {policy}. Speedup across the recorded calls: {report.speedup_dispatched:.2f}x")
    return OK


def _run_once(command: list, root: Path, ports_on: bool) -> tuple:
    import os
    import subprocess
    import tempfile

    env = dict(os.environ)
    if ports_on:
        env.pop("CUDA_ANYTHING_DISABLE", None)
        (root / STATE_DIR).mkdir(exist_ok=True)
    else:
        env["CUDA_ANYTHING_DISABLE"] = "1"
        env.pop("CUDA_ANYTHING_STATUS_FILE", None)
    # Read this child's dispatch record even if another benchmark is running.
    with tempfile.TemporaryDirectory(dir=root / STATE_DIR if ports_on else None) as scratch:
        status_file = Path(scratch) / "status.json"
        if ports_on:
            env["CUDA_ANYTHING_STATUS_FILE"] = str(status_file)
        started = time.perf_counter()
        done = subprocess.run(launchable(command), cwd=root, env=env, capture_output=True)
        seconds = time.perf_counter() - started
        used = _ports_used(status_file) if ports_on else None
        if ports_on:
            latest = root / STATE_DIR / "last-run-status.json"
            if status_file.is_file():
                status_file.replace(latest)
            else:
                latest.unlink(missing_ok=True)
    output = done.stdout + (b"" if done.returncode == 0 else b"\n" + done.stderr)
    return seconds, done.returncode, output, used


def _ports_used(status_file: Path):
    """How the ports fared in the last ports-on run: (calls that went to the GPU, problems). None if unknown."""
    try:
        data = json.loads(status_file.read_text())
    except (OSError, ValueError):
        return None
    ports = [p for p in data.get("ports", {}).values() if isinstance(p, dict)]
    calls = sum(p.get("gpu_calls", 0) for p in ports)
    problems = sorted({p["state"] for p in ports if p.get("state") not in (None, "ok")})
    return calls, problems


def cmd_app(args, command) -> int:
    """Time the whole program with ports off and on. This is the number a user feels."""
    if not command:
        print("usage: cuda-anything app -- <the command that runs your program>", file=sys.stderr)
        return USAGE
    if args.runs < 1:
        print("cuda-anything app: --runs must be at least 1", file=sys.stderr)
        return USAGE
    root = Path(args.root).resolve()
    if not lock.read(root)["ports"]:
        print("No ports enabled, so both runs would be the same.")
        return FAIL
    off, on, outputs_off, outputs_on, codes = [], [], set(), set(), set()
    usage = []
    for _ in range(args.runs):  # alternate, so drift in machine load hits both sides
        for ports_on, times, outputs in ((False, off, outputs_off), (True, on, outputs_on)):
            seconds, code, out, used = _run_once(command, root, ports_on=ports_on)
            if code != 0:
                # A program that fails has no speed worth writing down.
                side = "on" if ports_on else "off"
                print(f"The program exited with code {code} with ports {side}, so nothing was timed and nothing was saved.", file=sys.stderr)
                tail = out.decode(errors="replace").strip().splitlines()[-6:]
                print("\n".join("  " + line for line in tail), file=sys.stderr)
                if ports_on and off:
                    print("It ran with ports off, so an enabled port breaks it. `cuda-anything disable <target>` switches it out.", file=sys.stderr)
                return FAIL
            times.append(seconds), outputs.add(out), codes.add(code)
            if ports_on:
                usage.append(used)
    best_off, best_on = min(off), min(on)
    spread = max(max(off) / best_off, max(on) / best_on)
    result = {
        "runs": args.runs,
        "original_seconds": off,
        "ported_seconds": on,
        "speedup": best_off / best_on,
        "same_output": outputs_off == outputs_on and len(outputs_off) == 1,
        "exit_codes": sorted(codes),
        "port_calls": [item[0] if item is not None else None for item in usage],
    }
    (root / STATE_DIR).mkdir(exist_ok=True)
    (root / STATE_DIR / "app.json").write_text(json.dumps(result, indent=2) + "\n")
    dispatched = sum(1 for calls in result["port_calls"] if calls)
    if dispatched == args.runs:
        data = lock.read(root)
        data["app"] = {
            "original_seconds": round(best_off, 4),
            "ported_seconds": round(best_on, 4),
            "speedup": round(best_off / best_on, 3),
            "same_output": result["same_output"],
            "runs": args.runs,
        }
        lock.write(root, data)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_table([["ports off", _secs(best_off), _secs(max(off))], ["ports on", _secs(best_on), _secs(max(on))]], ["whole program", "best", "worst"]))
        print(f"\n{args.runs} run(s) each, alternating. Run-to-run spread: up to {spread:.2f}x.")
        if dispatched < args.runs:
            if all(item is None for item in usage):
                print("The program never called `cuda_anything.activate()` or produced a port usage record.")
            elif not dispatched:
                print("No call reached a port in the ports-on runs.")
            print(f"Port calls confirmed in {dispatched}/{args.runs} ports-on runs. The saved benchmark was left unchanged.")
            for problem in sorted({reason for item in usage if item is not None for reason in item[1]}):
                print(f"  reason: {problem}")
            print("  Check that `cuda_anything.activate()` runs before your own imports and that the inputs are above the size cutoff.")
        elif best_on < best_off:
            print(f"The whole program is {best_off / best_on:.2f}x faster with ports on.")
        else:
            print(f"The whole program is {best_on / best_off:.2f}x SLOWER with ports on.")
            print("The ported functions are faster, but loading the GPU library and warming it up costs more")
            print("than this run saves. Ports pay off in longer runs or with larger inputs.")
        if outputs_off == outputs_on and len(outputs_off) == 1:
            print("Program output: identical.")
        else:
            print("Program output: differs between runs (expected if it prints floats at full precision or timings).")
    if codes != {0}:
        print(f"Note: exit codes seen: {sorted(codes)}")
    return OK if best_on < best_off and dispatched == args.runs else FAIL


def cmd_go(args, command) -> int:
    """Scan, record, let a coding agent write the port, verify, bench, enable. One command."""
    from .go import go

    if not command:
        print('usage: cuda-anything go --agent "<agent command>" [target] -- <the command that runs your program>', file=sys.stderr)
        return USAGE
    return go(
        Path(args.root),
        command,
        agent=args.agent,
        target_spec=args.target,
        rounds=args.rounds,
        agent_timeout=args.agent_timeout,
        tol=_tolerance(args),
        cli_main=main,
    )


def cmd_report(args, command) -> int:
    """Write a result card (SVG) and a Markdown table from cuda-anything.lock."""
    from .card import card, markdown

    root = Path(args.root).resolve()
    data = lock.read(root)
    if not data["ports"]:
        print("No ports enabled, so there is nothing to report.")
        return FAIL
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cuda-anything-card.svg").write_text(card(data), encoding="utf-8")
    (out / "cuda-anything-report.md").write_text(markdown(data), encoding="utf-8")
    print(markdown(data))
    print(f"Wrote {out / 'cuda-anything-card.svg'} and {out / 'cuda-anything-report.md'}.")
    return OK


def cmd_enable(args, command) -> int:
    target = _target(args)
    verify_path = target.state_dir / "verify.json"
    bench_path = target.state_dir / "bench.json"
    if not verify_path.is_file() or not bench_path.is_file():
        print("Run `cuda-anything verify` and `cuda-anything bench` for this target first.", file=sys.stderr)
        return FAIL
    verified = json.loads(verify_path.read_text())
    benched = json.loads(bench_path.read_text())
    inputs = input_digest(target, load_cases(target.cases_dir))
    current = verification_fingerprint(inputs, _tolerance(args))
    if not verified.get("ok"):
        print("The last verify did not pass. Not enabling.", file=sys.stderr)
        return FAIL
    if verified.get("fingerprint") != current:
        print("The original, the port or the cases changed since the last verify. Run verify again.", file=sys.stderr)
        return FAIL
    if benched.get("input_fingerprint") != inputs.hexdigest():
        print("The saved benchmark does not match the current code and cases. Run bench again.", file=sys.stderr)
        return FAIL
    if not benched.get("port_wins_somewhere"):
        print("No size cutoff saved the required 10% of total recorded time. Not enabling.", file=sys.stderr)
        return FAIL
    if not target.module:
        print(f"{target.file} is not importable as a module, so it cannot be switched at run time.", file=sys.stderr)
        return FAIL
    data = lock.read(target.root)
    entry = {
        "spec": target.spec,
        "port": target.port_file.relative_to(target.root).as_posix(),
        "fingerprint": current,
        "code_fingerprint": code_fingerprint(target),
        "min_bytes": benched.get("min_bytes") or 0,
        "speedup": round(benched.get("speedup_with_size_cutoff") or 0.0, 3),
        "original_seconds": benched.get("original_seconds"),
        "port_seconds": benched.get("port_seconds"),
        "values_compared": (verified.get("floats_compared") or 0) + (verified.get("exact_values_compared") or 0),
        "mutates_arguments": bool(verified.get("mutates_arguments")),
        "cases": verified.get("cases"),
        "max_rel_error": verified.get("max_rel_error"),
        "device": (verified.get("device") or {}).get("name"),
        "tolerance": {"rtol": args.rtol, "atol": args.atol},
        "enabled_at": time.strftime("%Y-%m-%d"),
    }
    previous = data["ports"].get(target.slug, {})
    # The app timing covers the active code, device and dispatch settings together.
    runtime_fields = ("code_fingerprint", "device", "min_bytes", "mutates_arguments")
    if any(previous.get(key) != entry[key] for key in runtime_fields):
        data.pop("app", None)
    data["ports"][target.slug] = entry
    lock.write(target.root, data)
    print(f"Enabled {target.spec}. Add `import cuda_anything; cuda_anything.activate()` at the top of your entry point if it is not there yet.")
    print("Next: cuda-anything app -- <command>   (times the whole program, startup included)")
    return OK


def cmd_disable(args, command) -> int:
    target = _target(args)
    data = lock.read(target.root)
    if data["ports"].pop(target.slug, None) is None:
        print(f"{target.spec} was not enabled.")
        return OK
    data.pop("app", None)
    lock.write(target.root, data)
    print(f"Disabled {target.spec}. The original runs again.")
    return OK


def _port_state(root: Path, slug: str, entry: dict) -> tuple:
    """Returns (state, detail) for one enabled port."""
    try:
        target = resolve(entry["spec"], root)
    except TargetError as error:
        return "broken", str(error)
    try:
        tol = Tolerance.from_lock(entry)
    except ValueError as error:
        return "broken", str(error)
    try:
        cases = load_cases(target.cases_dir)
        if not cases:
            # Recorded cases are often too large to commit. Without them, the code can still be checked.
            if code_fingerprint(target) != entry.get("code_fingerprint"):
                return "stale", "the original or the port changed since it was verified"
            return "ok", "cases not present here; code unchanged"
        current = fingerprint(target, cases, tol)
    except TargetError as error:
        return "broken", str(error)
    if current != entry.get("fingerprint"):
        return "stale", "the original, the port or the cases changed since it was verified"
    return "ok", ""


def cmd_status(args, command) -> int:
    root = Path(args.root).resolve()
    ports = lock.read(root)["ports"]
    if not ports:
        print("No ports enabled.")
        return OK
    rows = []
    for slug, entry in sorted(ports.items()):
        state, detail = _port_state(root, slug, entry)
        cutoff = _size(entry["min_bytes"]) if entry.get("min_bytes") else "any size"
        rows.append([entry["spec"], state, f"{entry.get('speedup', 0):.2f}x", cutoff, str(entry.get("cases", "")), detail])
    print(_table(rows, ["target", "state", "speedup", "used from", "cases", "note"]))
    return OK


def cmd_check(args, command) -> int:
    """For CI: every enabled port must still match its evidence. Re-verifies where a GPU is present."""
    root = Path(args.root).resolve()
    ports = lock.read(root)["ports"]
    if not ports:
        print("No ports enabled. Nothing to check.")
        return OK
    failed = False
    have_gpu = devices.usable()
    for slug, entry in sorted(ports.items()):
        state, detail = _port_state(root, slug, entry)
        if state != "ok":
            failed = True
            print(f"FAIL  {entry['spec']}: {state}: {detail}")
            continue
        target = resolve(entry["spec"], root)
        if not have_gpu or not load_cases(target.cases_dir):
            why = "no GPU here" if not have_gpu else "no recorded cases here"
            print(f"ok    {entry['spec']}: evidence is current (not re-run: {why})")
            continue
        tol = Tolerance.from_lock(entry)
        try:
            report = run_verify(target, tol)
        except Exception as error:
            failed = True
            print(f"FAIL  {entry['spec']}: verify crashed: {type(error).__name__}: {error}")
            continue
        if report.ok:
            print(f"ok    {entry['spec']}: {report.passed}/{report.cases} replayed, {report.fresh_passed}/{report.fresh_run} fresh")
        else:
            failed = True
            print(f"FAIL  {entry['spec']}: {len(report.failures)} mismatch(es)")
    return FAIL if failed else OK


# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cuda-anything", description="Move slow CPU code onto the GPU, one function at a time, checked against the original.")
    parser.add_argument("--version", action="version", version=f"cuda-anything {__version__}")
    parser.add_argument("--root", default=".", help="project root (default: current directory)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add(name, func, help_text, target=False, tolerance=False):
        p = sub.add_parser(name, help=help_text)
        if target:
            p.add_argument("target", help="module:function or path/file.py:function")
        if tolerance:
            p.add_argument("--rtol", type=float, default=None, help="relative float tolerance (default depends on dtype)")
            p.add_argument("--atol", type=float, default=None, help="absolute float tolerance (default depends on dtype)")
        p.set_defaults(func=func)
        return p

    add("doctor", cmd_doctor, "show the GPU and libraries found on this machine")
    p = add("go", cmd_go, "the whole loop in one command, with a coding agent writing the port", tolerance=True)
    p.add_argument("target", nargs="?", help="module:function to port (default: the top result of a scan)")
    p.add_argument("--agent", required=True, help='command that reads a prompt on stdin and edits files, for example "claude -p --permission-mode acceptEdits"')
    p.add_argument("--rounds", type=int, default=4, help="how many attempts the agent gets (default 4)")
    p.add_argument("--agent-timeout", type=int, default=1200, help="seconds per attempt (default 1200)")
    p = add("scan", cmd_scan, "profile your program and rank functions worth porting")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--min-share", type=float, default=0.02, help="hide functions below this share of the run (default 0.02)")
    p = add("record", cmd_record, "save real calls of one function while your program runs", target=True)
    p.add_argument("--max-cases", type=int, default=200)
    p.add_argument("--max-gb", type=float, default=2.0, help="stop saving cases once they take this much disk (default 2)")
    p = add("port", cmd_port, "create the port file and the task description for your coding agent", target=True)
    p.add_argument("--force", action="store_true")
    p = add("verify", cmd_verify, "replay the recorded calls through the port and compare", target=True, tolerance=True)
    p.add_argument("--no-fresh", action="store_true", help="skip the extra inputs the port has not seen")
    p.add_argument("--json", action="store_true")
    p = add("bench", cmd_bench, "time original against port, including transfers", target=True)
    p.add_argument("--budget", type=float, default=0.3, help="seconds to spend per case and side (default 0.3)")
    p.add_argument("--json", action="store_true")
    p = add("app", cmd_app, "time the whole program with ports off and on")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--json", action="store_true")
    p = add("report", cmd_report, "write a result card (SVG) and a Markdown table for a pull request or README")
    p.add_argument("--out", default=".", help="directory to write into (default: current directory)")
    add("enable", cmd_enable, "switch a verified, faster port on", target=True, tolerance=True)
    add("disable", cmd_disable, "switch a port off", target=True)
    add("status", cmd_status, "list enabled ports and whether their evidence is current")
    add("check", cmd_check, "for CI: fail if any enabled port is stale or no longer matches")
    return parser


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own, command = _split(argv)
    args = build_parser().parse_args(own)
    for stream in (sys.stdout, sys.stderr):
        # A function's source or an agent's log can hold characters a redirected Windows console cannot encode.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    try:
        return args.func(args, command)
    except TargetError as error:
        print(f"cuda-anything: {error}", file=sys.stderr)
        return USAGE


if __name__ == "__main__":
    raise SystemExit(main())
