# Changelog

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
