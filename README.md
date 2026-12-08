<p align="center">
  <img src="docs/assets/banner.svg" alt="cuda-anything: move slow CPU code onto the GPU, one function at a time, checked against the original" width="100%">
</p>

<p align="center"><b>Move slow CPU code onto the GPU. One function at a time. Checked against the original.</b></p>

<p align="center">
  <a href="https://github.com/Abelo9996/cuda-anything/actions/workflows/ci.yml"><img src="https://github.com/Abelo9996/cuda-anything/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-a3e635" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/ports-CuPy%20%C2%B7%20Numba%20%C2%B7%20PyTorch%20%C2%B7%20raw%20CUDA-2dd4bf" alt="Ports can use CuPy, Numba, PyTorch or raw CUDA">
  <img src="https://img.shields.io/badge/agent%20skill-included-8ab8fb" alt="Agent skill included">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-555" alt="MIT license"></a>
</p>

A coding agent can write a GPU version of your function in a minute. Whether it gives the same answers, and whether it is faster once the data has travelled to the GPU and back, is the part nobody checks.

**cuda-anything checks it.** It finds the function worth porting, records how the original really behaves, replays those calls through the port, times both with transfers included, and only then switches the port in. On a machine without a GPU the original keeps running.

<p align="center"><img src="docs/assets/demo.svg" alt="cuda-anything scan, record, verify, bench and app on the rbf example" width="760"></p>

This is a real run of [`examples/rbf`](examples/rbf).

## Install

```sh
pip install git+https://github.com/Abelo9996/cuda-anything     # into your project's environment
cuda-anything doctor                                           # shows the GPU and libraries it can see
```

Recording needs Python 3.12 or newer. Everything else runs on 3.9+.

## Use

```sh
cuda-anything scan -- python run.py                       # what is slow
cuda-anything record kernels.rbf:rbf_kernel -- python run.py
cuda-anything port kernels.rbf:rbf_kernel                 # hands the task to your agent
cuda-anything verify kernels.rbf:rbf_kernel               # same answers?
cuda-anything bench kernels.rbf:rbf_kernel                # faster, and from what input size?
cuda-anything enable kernels.rbf:rbf_kernel
cuda-anything app -- python run.py                        # is the whole program faster?
```

| command | what it does |
|---|---|
| `scan -- <cmd>` | profiles your program and ranks your own functions by time, counting the library calls they make. Flags functions called many times with tiny inputs, where a GPU port loses. |
| `record <target> -- <cmd>` | saves up to 200 real calls of one function: arguments, return value, changes made to arguments in place, and time. No source edits. |
| `port <target>` | creates `cuda_ports/<name>.py` with the right signature and a `TASK.md` that states the contract for your coding agent. |
| `verify <target>` | replays every recorded call through the port and compares. Then replays them again with the array contents shuffled, answered by the original on the spot. |
| `bench <target>` | times original against port on the recorded calls, transfers included, and finds the input size from which the port wins. |
| `enable` / `disable` | switches the port in or out. `enable` refuses a port that did not verify or is not faster. |
| `app -- <cmd>` | times the whole program with ports off and on, alternating runs. |
| `status` / `check` | shows enabled ports. `check` fails in CI when the original or the port changed since verification, and re-verifies where a GPU and the cases are present. |
| `doctor` | shows what GPU and libraries are installed here. |

A target is `package.module:function` or `path/to/file.py:function`.

To use enabled ports, add two lines at the top of your entry point, before your own imports:

```python
import cuda_anything
cuda_anything.activate()
```

`CUDA_ANYTHING_DISABLE=1` runs the original everywhere.

## Measured, not promised

| example | device | the function | the whole program | values compared | largest relative error |
|---|---|---|---|---|---|
| [`rbf`](examples/rbf): kernel width sweep, float32 | Apple M4 GPU, PyTorch 2.15 | 4.92 s to 147 ms, **33.4x** | 5.24 s to 3.15 s, **1.66x** | 407,529,010 | 5.8e-06 |

Both speedups are true and the gap matters. The function is 33 times faster. The program is 1.66 times faster, because loading the GPU library and warming it up costs about two and a half seconds of a five second run. `bench` reports the first number, `app` reports the second, and you should look at both.

**No NVIDIA numbers yet.** Everything above was measured on an Apple GPU through PyTorch. The tool detects NVIDIA devices through CuPy, Numba and PyTorch, but no result from NVIDIA hardware has been produced or checked for this repository so far. They will be added to this table with the device named.

## What makes a GPU port different to check

- **Floats are not bit-identical.** A GPU sums in a different order and rounds differently. Floats are compared within a tolerance that depends on the dtype (float32: `rtol 1e-4`, float64: `rtol 1e-9`, both adjustable) and the largest error seen is reported. Integers, booleans, shapes, dtypes, structure, and NaN and infinity positions must match exactly. A port that returns float32 where the original returned float64 fails.
- **Transfers can eat the gain.** Ports take host data and return host data, so every benchmark includes copying to the GPU and back. `bench` finds the input size below which the CPU is faster, and the switch uses it: small inputs stay on the CPU.
- **A port can cheat.** After the recorded calls, `verify` runs them again with shuffled array contents and asks the original for the answer on the spot. A port that memorized recorded outputs fails here.
- **In-place effects count.** If the original writes into an argument, the port must leave that argument in the same state.
- **Not every machine has the GPU.** With no GPU the original runs. If a port raises at run time (out of GPU memory, for example) the original takes over with one warning. For functions that write into their arguments the error is raised instead, because the arguments may be half written.
- **Code changes.** A port is tied to the exact source of the original function. Edit the original and the port is ignored at the next start until it is verified again.

### What a failed verify looks like

A port that quietly computes in float32 and casts back to float64 (first failing case shown):

```
replayed 0/20 recorded call(s), 0/20 fresh input(s)
largest float error: 0.000786 absolute, 0.00404 relative, over 237480 values

  case 0000 (replay)
    return value: values differ beyond tolerance (192 of 192 elements; worst at index (28, 0):
    expected -1.5384904029973403, got -1.538488745689392, abs err 1.66e-06, rel err 1.08e-06;
    allowed rtol 1e-09, atol 1e-12)

  ...

MISMATCH
```

That is what the agent gets to work with: which case, which value, by how much.

## GPUs

| device | reached through | status |
|---|---|---|
| NVIDIA (CUDA) | CuPy, Numba, PyTorch, raw kernels | detected and supported by design. Not yet measured in this repository. |
| Apple GPU | PyTorch | measured, see above. float32 only, because the Apple backend has no float64. |

## Limits

- Python only: NumPy, SciPy and plain-Python functions.
- It checks what your program exercised while recording, plus the shuffled replays. Inputs of a kind that never occurred are not covered.
- Functions must be deterministic and return picklable values. Methods work when the instance can be pickled. Generators and async functions are not supported.
- Ports are host-in, host-out. Keeping data on the GPU across several ported functions is not supported yet, so port the function that contains the loop, not the small ones inside it.
- Recorded cases can be large and stay out of version control by default. `record --max-gb` caps them.
- `verify` and `bench` must run on the machine with the GPU.

## Use with a coding agent

[`skills/cuda-anything/SKILL.md`](skills/cuda-anything/SKILL.md) teaches the loop, and every `port` command writes a `TASK.md` with the contract and the original source next to the port. For Claude Code:

```sh
git clone https://github.com/Abelo9996/cuda-anything
cp -r cuda-anything/skills/cuda-anything ~/.claude/skills/
```

Then ask: *"Find the slowest function in this project and port it to the GPU with cuda-anything."*

## Development

```sh
uv venv --python 3.13 && uv pip install -e ".[dev]"
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
