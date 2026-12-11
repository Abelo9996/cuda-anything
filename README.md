# cuda-anything

GPU benchmark toolkit for Python. Replay real inputs, compare CPU and CUDA results, and measure the full run including transfers.

<a href="https://abelo9996.github.io/cuda-anything/">
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/walkthrough-cover.png">
  <img src="docs/walkthrough.gif" alt="Switch between measured Python workloads and open the CUDA crossover result" width="880">
</picture>
</a>

[Watch the walkthrough](https://abelo9996.github.io/cuda-anything/watch.html) · [Inspect the recorded result](examples/sklearn-mds/cuda-anything-card.svg)

**[Explore the benchmarks →](https://abelo9996.github.io/cuda-anything/)** · [Try a Python example](examples/sklearn-mds) · [Share a GPU measurement](https://github.com/Abelo9996/cuda-anything/issues/new?template=benchmark.yml)

[![CI](https://github.com/Abelo9996/cuda-anything/actions/workflows/ci.yml/badge.svg)](https://github.com/Abelo9996/cuda-anything/actions/workflows/ci.yml)

<a id="try-a-result-on-any-laptop"></a>

## Make your first result card

From an activated Python 3.9+ virtual environment, generate a result card using the hardware measurements included with the example:

```sh
git clone https://github.com/Abelo9996/cuda-anything.git
cd cuda-anything
python -m pip install .
cd examples/sklearn-mds
cuda-anything report --out report
```

Open `report/cuda-anything-card.svg` to see the recorded result. Generating the card works on a CPU. To measure your own port, use the [workflow below](#use) on a supported GPU.

When you run `cuda-anything app`, every ports-on repetition must reach a port before the tool updates the whole-program result in the lock file. If a repetition falls back to the CPU, the previous card can still be reproduced. Adding or removing a port, or changing its active code, device or dispatch settings, clears the whole-program row. Run `cuda-anything app` again to measure that configuration.

<details>
<summary>Watch a simulation move to the GPU</summary>

![Recorded scan, replay and benchmark of the N-body example](docs/assets/demo.gif)

On an NVIDIA RTX 4060, the port compared 380,840 float64 values. The function ran 29.16× faster and the whole simulation ran 5.00× faster. [Full transcript](docs/assets/demo.txt)

</details>

## Install

```sh
pip install git+https://github.com/Abelo9996/cuda-anything     # into your project's environment
cuda-anything doctor                                           # shows the GPU and libraries it can see
```

Recording needs Python 3.12 or newer. Everything else runs on 3.9+.

## Use

[Use in the reference](docs/REFERENCE.md#use).

<a id="or-in-one-command"></a>
[Or in one command](docs/REFERENCE.md#or-in-one-command)

<a id="step-by-step"></a>
[Step by step](docs/REFERENCE.md#step-by-step)

## Measured, not promised

Read the CPU and GPU timing in the context of the tested machine and workload.

[Measured, not promised in the reference](docs/REFERENCE.md#measured-not-promised).

## What makes a GPU port different to check

[What makes a GPU port different to check in the reference](docs/REFERENCE.md#what-makes-a-gpu-port-different-to-check).

<a id="what-a-failed-verify-looks-like"></a>
[What a failed verify looks like](docs/REFERENCE.md#what-a-failed-verify-looks-like)

## GPUs

| device | reached through | status |
|---|---|---|
| NVIDIA (CUDA) | CuPy, PyTorch | measured on an RTX 4060, see above |
| NVIDIA (CUDA) | Numba, raw CUDA kernels | a port is any Python function, so these work the same way. No example in this repository yet. |
| Apple GPU | PyTorch | measured on an M4. float32 only, because the Apple backend has no float64. |

cuda-anything never imports a GPU library into your program. It finds NVIDIA devices through `nvidia-smi`, and `doctor` and the reports ask PyTorch about the Apple GPU in a separate process, so the only GPU code in your process is the port you chose to enable.

## Limits

- Python only: NumPy, SciPy and plain-Python functions.
- It checks what your program exercised while recording, plus the shuffled replays. Inputs of a kind that never occurred are not covered.
- Functions must be deterministic and return picklable values. Methods and class methods work when the instance can be pickled, and the whole object is compared after the call. Generators, async functions and decorated functions are refused: port an undecorated helper instead.
- Ports are host-in, host-out. Keeping data on the GPU across several ported functions is not supported yet, so port the function that contains the loop, not the small ones inside it.
- Recorded cases can be large and stay out of version control by default. `record --max-gb` caps them.
- The size cutoff is measured on the machine that ran `bench`. Run `bench` and `enable` again on the machine that will run the code.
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
uv venv --python 3.13
uv pip install -e ".[dev]"
uv run --no-sync python -m pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
