# Changelog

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
