<p align="center">
  <a href="https://abelo9996.github.io/cuda-anything/"><img src="docs/assets/banner.svg" alt="CUDA Anything. A scikit-learn MDS program fell from 41.29 seconds to 5.21 seconds on an RTX 4060. Explore the measurements." width="100%"></a>
</p>

# cuda-anything

Port one slow Python function to a GPU, replay real inputs to check the answers, and measure the whole program with transfers included. In the [scikit-learn MDS example](examples/sklearn-mds), one function ran **13.57× faster** on an RTX 4060. The entire program ran **7.92× faster** with the same printed output.

**[Explore five recorded benchmarks →](https://abelo9996.github.io/cuda-anything/)** · [Inspect the MDS transcript](docs/assets/demo-rtx4060-sklearn-mds.txt) · [Share a GPU measurement](https://github.com/Abelo9996/cuda-anything/issues/new?template=benchmark.yml)

[![CI](https://github.com/Abelo9996/cuda-anything/actions/workflows/ci.yml/badge.svg)](https://github.com/Abelo9996/cuda-anything/actions/workflows/ci.yml)

## Try a result on any laptop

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
<summary>Watch the recorded N-body run on an RTX 4060</summary>

![Recorded scan, replay and benchmark of the N-body example](docs/assets/demo.gif)

The port compared 380,840 float64 values. The function ran 29.16× faster and the whole simulation ran 5.00× faster. [Full transcript](docs/assets/demo.txt)

</details>

## Install

```sh
pip install git+https://github.com/Abelo9996/cuda-anything     # into your project's environment
cuda-anything doctor                                           # shows the GPU and libraries it can see
```

Recording needs Python 3.12 or newer. Everything else runs on 3.9+.

## Use

```sh
cuda-anything scan -- python run.py                          # what is slow
cuda-anything record nbody.forces:accelerations -- python run.py
cuda-anything port nbody.forces:accelerations                # hands the task to your agent
cuda-anything verify nbody.forces:accelerations              # same answers?
cuda-anything bench nbody.forces:accelerations               # faster, and from what input size?
cuda-anything enable nbody.forces:accelerations
cuda-anything app -- python run.py                           # is the whole program faster?
```

### Or in one command

```sh
cuda-anything go --agent "claude -p --permission-mode acceptEdits" -- python run.py
```

`go` scans, picks the top function, records it, hands the task to your agent, and runs `verify` on what comes back. A rejected port goes back to the agent with the exact mismatch, up to four rounds. Only a port that matches and is faster gets enabled. Then it times the whole program and writes the result card.

The agent can be any command that reads a prompt on standard input and edits files in the current directory. cuda-anything stays the judge:

- the agent is told to write one file, and the run stops if the original function was touched,
- a port that was not changed, cannot be imported, does not match or is not faster is sent back with the reason,
- if no attempt passes, nothing is enabled and the original keeps running.

`go` is tested end to end with scripted stand-in agents. Results with real agents depend on the agent.

### Step by step

| command | what it does |
|---|---|
| `scan -- <cmd>` | profiles your program and ranks your own functions by time, counting the library calls they make. Flags functions called many times with tiny inputs, where a GPU port loses. When the time is inside an installed package, it follows it down and names the function there that is worth porting. |
| `record <target> -- <cmd>` | saves up to 200 real calls of one function: arguments, return value, changes made to arguments in place, and time. No source edits. |
| `port <target>` | creates `cuda_ports/<name>.py` with the right signature and a `TASK.md` that states the contract for your coding agent. |
| `verify <target>` | replays every recorded call through the port and compares. Then replays them again with the array contents shuffled, answered by the original on the spot. If the original rejects shuffled data (a matrix that must stay symmetric, times that must increase), the data is reordered or rescaled instead. |
| `bench <target>` | times original against port on the recorded calls, transfers included, and finds the input size from which the port wins. |
| `enable` / `disable` | switches the port in or out. `enable` refuses a port that did not verify or is not faster. |
| `app -- <cmd>` | times the whole program with ports off and on, alternating runs. Refuses to time a program that fails. |
| `report` | writes a result card (SVG) and a Markdown table from the lock file, for a pull request or a README. |
| `status` / `check` | shows enabled ports. `check` fails in CI when the original or the port changed since verification, and re-verifies where a GPU and the cases are present. |
| `doctor` | shows what GPU and libraries are installed here. |
| `go --agent <cmd> -- <cmd>` | all of the above in one command, with a coding agent writing the port. |

A target is `package.module:function`, `path/to/file.py:function` or `module:Class.method`. It can live in your project or in an installed package, so you can port a function inside a dependency without forking it.

To use enabled ports, add two lines at the top of your entry point, before your own imports:

```python
import cuda_anything
cuda_anything.activate()
```

`CUDA_ANYTHING_DISABLE=1` runs the original everywhere.

## Measured, not promised

How small is too small for the GPU? In the recorded RBF kernel runs, the port first won at **16.4 kB on the [RTX 4060](https://abelo9996.github.io/cuda-anything/#rbf-cuda)** and **65.5 kB on the [Apple M4](https://abelo9996.github.io/cuda-anything/#rbf-m4)**. Open either run to see the timings for each printed case.

[![RBF function speedup over each machine’s own CPU at five recorded input sizes. The RTX 4060 first wins at 16.4 kB and the Apple M4 at 65.5 kB.](docs/assets/rbf-crossover.png)](examples/rbf/README.md#measured)

| example | port written with | device | the function | the whole program | values compared | largest relative error |
|---|---|---|---|---|---|---|
| [`sklearn-mds`](examples/sklearn-mds): the core of MDS inside [scikit-learn](https://github.com/scikit-learn/scikit-learn) 1.9.1, unmodified | CuPy 14.2 | NVIDIA RTX 4060 | 39.90 s to 2.94 s, **13.6x** | 41.29 s to 5.21 s, **7.9x** | 26,481,624 | 3.9e-09 |
| [`minisom`](examples/minisom): batch training inside the [MiniSom](https://github.com/JustGlowing/minisom) library, unmodified | CuPy 14.2 | NVIDIA RTX 4060 | 9.59 s to 635 ms, **15.1x** | 10.13 s to 1.88 s, **5.4x** | 969,328 | under 1e-11 |
| [`nbody`](examples/nbody): gravity, float64 | CuPy 14.2 | NVIDIA RTX 4060 | 2.85 s to 98 ms, **29.2x** | 4.84 s to 0.97 s, **5.0x** | 380,840 | 1.1e-11 |
| [`rbf`](examples/rbf): kernel sweep, float32 | PyTorch 2.14 | NVIDIA RTX 4060 | 4.27 s to 167 ms, **25.6x** | 4.63 s to 2.68 s, **1.73x** | 407,529,010 | 5.9e-06 |
| [`rbf`](examples/rbf): same port, unchanged | PyTorch 2.15 | Apple M4 GPU | 4.92 s to 147 ms, **33.4x** | 5.24 s to 3.15 s, **1.66x** | 407,529,010 | 5.8e-06 |

<p align="center"><img src="examples/minisom/cuda-anything-card.svg" alt="Result card for the MiniSom example on an NVIDIA RTX 4060" width="640"></p>

The card above is what `cuda-anything report` writes. The NVIDIA machine is a Ryzen 7 5700X with an RTX 4060 (8 GB) on Windows 11, Python 3.13, NumPy 2.5. The transcripts are in [`docs/assets`](docs/assets).

Both columns are true and the gap between them matters. `bench` times the function. `app` times the program a user actually runs, startup included. In the `rbf` rows the function is 25 to 33 times faster but the program gains much less, because importing PyTorch takes about two seconds of a five second run. Look at both numbers before you keep a port.

## What makes a GPU port different to check

- **Floats are not bit-identical.** A GPU sums in a different order and rounds differently. Floats are compared within a tolerance that depends on the dtype (float32: `rtol 1e-4`, float64: `rtol 1e-9`, both adjustable) and the largest error seen is reported. Integers, booleans, shapes, dtypes, structure, and NaN and infinity positions must match exactly. A port that returns float32 where the original returned float64 fails.
- **Transfers can eat the gain.** Ports take host data and return host data, so every benchmark includes copying to the GPU and back. A port has to save at least 10% to count as faster, so timing noise cannot win. `bench` finds the input size below which the CPU is faster, and the switch uses it: small inputs stay on the CPU. If the original function, port or recorded cases change, rerun both verify and bench before enabling. Older benchmark files also need one fresh bench run.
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
