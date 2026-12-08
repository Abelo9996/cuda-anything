# rbf: a kernel width sweep

`run.py` tries five kernel widths at five data sizes. Almost all of its time goes into `kernels/rbf.py:rbf_kernel`, which builds a similarity matrix one row at a time in float32.

`cuda_ports/kernels_rbf_rbf_kernel.py` is the GPU port, written with PyTorch. It runs on an NVIDIA device when there is one and on an Apple GPU otherwise.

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

Apple M4 (16 GB), macOS, Python 3.13, NumPy 2.5, PyTorch 2.15 on the Apple GPU. Full transcript: [`docs/assets/demo.txt`](../../docs/assets/demo.txt).

| | original | port | |
|---|---|---|---|
| the function, 25 recorded calls | 4.92 s | 147 ms | 33.4x |
| the whole program, startup included | 5.24 s | 3.15 s | 1.66x |

407,529,010 float32 values compared, largest relative error 5.8e-06. The port loses below 65.5 kB of input, so those calls stay on the CPU.

The gap between 33x and 1.66x is the cost of loading the GPU library and warming it up, in a program that only runs for five seconds.
