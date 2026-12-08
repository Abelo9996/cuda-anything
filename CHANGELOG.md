# Changelog

## 0.5.0

- New example `examples/sklearn-mds`: the core of scikit-learn's MDS, ported without touching scikit-learn. Measured on an NVIDIA RTX 4060: the function 13.6x, the whole program 41.3 s to 5.2 s.
- `scan` follows the time into installed packages. When your own function is a thin caller, it lists the functions on the way down, marks the ones that cannot be ported because a decorator wraps them, and names the one to record.
- `go` uses that too: when the top function of the project is a thin caller, the agent is given the function inside the package.
- `scan` charges the time of generator expressions, comprehensions and lambdas to the function that holds them. A function that did its work inside `sum(... for ...)` used to show a few percent.
- `verify` still builds fresh inputs when the original rejects shuffled data. It reorders rows (rows and columns together for square arrays, which keeps a symmetric matrix symmetric), then tries rescaling, and says which one it used. Before, such a function was checked against its recorded answers only.
- `app` refuses to time a program that exits with an error, shows the error, and saves nothing. It used to store the timing of the crash.
- Windows: `scan -- python run.py` inside a virtual environment runs that environment's Python. Windows picked the base installation, so the program could not import its packages.
- Suggested commands quote paths that contain spaces.

## 0.4.3

- Windows: `go --agent` keeps the backslashes of a Windows path in the agent command and finds agents that are installed as `.cmd` files. The test suite now also runs on Windows.
- Source files, task files and agent logs are read and written as UTF-8 on every platform. A function with non-ASCII text in it could fail or be garbled on Windows.
- `doctor` and the reports ask PyTorch whether the Apple GPU can really be used instead of inferring it from the macOS version.

## 0.4.2

- `app` tells you when no call reached a port (no GPU, `activate()` missing, inputs below the cutoff) instead of reporting a meaningless timing, and exits non-zero.
- `go` prefers functions whose calls are long enough to be worth a trip to the GPU.
- `SECURITY.md` and an issue template.

## 0.4.1

Fixes from an independent review, each with a regression test:

- A decorated function is refused as a target. Its port verified, then replaced the decorator at run time and returned different results.
- The shuffled re-check now works for arrays that are not C-ordered. It was silently a no-op for them, so a port that memorized answers could pass.
- The shuffled re-check reaches arrays held inside objects, and `verify` says so when a call has nothing to shuffle.
- A port has to save at least 10% to count as faster. Timing noise could let a port that only calls the original win.
- Class methods can be recorded, verified and ported.
- Recording from several threads no longer mixes up or loses cases.
- A function defined in the script being run is reported as not switchable instead of silently never being used. `src/` used as a package resolves correctly.
- Comparison: masked arrays compare their masks, complex numbers compare both parts when one is NaN, missing dates match, structured arrays get float tolerance per field, object graphs with cycles end, and objects with `__slots__` or `__call__` compare by content.
- Generators and async functions are refused up front.
- GPU detection on Apple silicon no longer starts a child process, which made every command slow.

## 0.4.0

- `go --agent "<command>" -- <program>`: the whole loop in one command. A coding agent writes the port, `verify` judges it, and a rejected port goes back to the agent with the exact mismatch. Stops if the agent touches the original function.

## 0.3.0

- `report` writes a result card (SVG) and a Markdown table from the lock file.
- `enable` and `app` now store their measurements in the lock file, so a report can be rebuilt from a clone.
- Animated demo in the README, generated from the real transcript by `scripts/render_gif.py`.

## 0.2.0

- A target can be a function or method inside an installed package, so a dependency can be ported without forking it.
- `verify` compares objects that hold bound methods, functions and NumPy random state by content. A method's object is checked in full after the call.
- New example `examples/minisom`: batch training of the MiniSom library, unmodified, measured on an NVIDIA RTX 4060.

## 0.1.1

- GPU detection no longer imports CuPy, PyTorch or Numba into the process. It uses `nvidia-smi` and package metadata. This removed about two seconds of startup and a crash seen on Windows with CuPy and PyTorch both installed.
- A port verified on one operating system is no longer reported as changed on another because of line endings.
- Lock files store paths with forward slashes on every system.
- New example `examples/nbody` (float64, CuPy), measured on an NVIDIA RTX 4060. `examples/rbf` now has NVIDIA numbers as well.

## 0.1.0

First release.

- `scan`: profile a program and rank its own functions by time, counting the library calls they make.
- `record`: save real calls of one function (arguments, return value, in-place effects, time) without editing the source. Needs Python 3.12+.
- `port`: create the port file and a `TASK.md` contract for a coding agent.
- `verify`: replay recorded calls through the port, then replay them with shuffled array contents answered by the original. Floats within a dtype-aware tolerance, everything else exact.
- `bench`: original against port with transfers included, first call reported separately, and the input size from which the port wins.
- `app`: time the whole program with ports off and on.
- `enable`, `disable`, `status`, `check`, `doctor`.
- `cuda_anything.activate()`: run-time switch with a size cutoff, CPU fallback, and a guard that ignores a port once the original changes.
- Detects NVIDIA devices through CuPy, Numba or PyTorch, and Apple GPUs through PyTorch.
- Example `examples/rbf`, verified and measured on an Apple M4 GPU.
