# rbf: a kernel width sweep

`run.py` tries five kernel widths at five data sizes. Almost all of its time goes into `kernels/rbf.py:rbf_kernel`, which builds a similarity matrix one row at a time in float32.

`cuda_ports/kernels_rbf_rbf_kernel.py` is the GPU port, written with PyTorch. It runs on an NVIDIA device when there is one and on an Apple GPU otherwise.

## Reproduce the saved result card on a CPU

Install the CLI using the [repository instructions](../../README.md#install). From the repository root:

```sh
cd examples/rbf
cuda-anything report --out report
```

Open `report/cuda-anything-card.svg` or copy the table from `report/cuda-anything-report.md`. Both use the [saved RTX 4060 lock](cuda-anything.lock). The [committed card](cuda-anything-card.svg) shows the dispatch speedup (25.7×) and the whole-program timings in that lock (4.65 s to 2.67 s). Generating these files requires no GPU or recorded case arrays.

![RBF result card from the saved NVIDIA RTX 4060 measurements](cuda-anything-card.svg)

## Reproduce

```sh
pip install git+https://github.com/Abelo9996/cuda-anything torch
cd examples/rbf

cuda-anything scan -- python run.py
cuda-anything record kernels.rbf:rbf_kernel -- python run.py   # about 800 MB of cases
cuda-anything verify kernels.rbf:rbf_kernel
cuda-anything bench kernels.rbf:rbf_kernel
cuda-anything enable kernels.rbf:rbf_kernel
cuda-anything app -- python run.py
```

The recorded cases are not in the repository because they are large. `record` rebuilds them.

## Measured

![RBF function speedup for the RTX 4060 and Apple M4 at five input sizes, with the CPU baseline at 1×.](../../docs/assets/rbf-crossover.png)

The chart uses the 13 case timings printed in each transcript. The points are medians for each input size, and the bars show the range. To contribute a measurement from another machine, include your cutoff and device in the [benchmark form](https://github.com/Abelo9996/cuda-anything/issues/new?template=benchmark.yml).

The tables below use the linked console transcripts. Their function rows time all 25 cases on the port. The saved card uses the lock’s dispatch cutoff, which keeps small inputs on the CPU. The lock and console transcript also contain separate whole-program timings.

On an NVIDIA RTX 4060 (8 GB), Ryzen 7 5700X, Windows 11, Python 3.13, NumPy 2.5, PyTorch 2.14 with CUDA 13. Transcript: [`docs/assets/demo-rtx4060-rbf.txt`](../../docs/assets/demo-rtx4060-rbf.txt).

| | original | port | |
|---|---|---|---|
| the function, 25 recorded calls | 4.27 s | 167 ms | 25.6x |
| the whole program, startup included | 4.63 s | 2.68 s | 1.73x |

On an Apple M4 (16 GB), macOS, Python 3.13, NumPy 2.5, PyTorch 2.15 on the Apple GPU, with the same port file. Transcript: [`docs/assets/demo-apple-m4.txt`](../../docs/assets/demo-apple-m4.txt).

| | original | port | |
|---|---|---|---|
| the function, 25 recorded calls | 4.92 s | 147 ms | 33.4x |
| the whole program, startup included | 5.24 s | 3.15 s | 1.66x |

Each run compared 407,529,010 float32 values. The largest relative error was 5.86e-06 on the RTX 4060 and 5.83e-06 on the M4. The port loses on the smallest inputs, so those calls stay on the CPU. The cutoff differs by machine (16 kB on the RTX 4060, 65 kB on the M4), which is why `bench` and `enable` should run where the code will run.

### First call and warm cases

| Device transcript | First port call, including setup | Warm port time, 4.1 kB inputs |
| --- | ---: | ---: |
| [RTX 4060](../../docs/assets/demo-rtx4060-rbf.txt) | 200.4 ms | 0.334 ms |
| [Apple M4](../../docs/assets/demo-apple-m4.txt) | 212.8 ms | 1.2 ms |

The warm column is the median of the three printed 4.1 kB cases. Each case reports its best timed call, including transfers. The first call was timed separately after loading the port. The whole-program measurement also includes imports, startup and the rest of the workload. The transcripts give their combined time.
