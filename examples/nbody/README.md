# nbody: a small gravity simulation

`run.py` steps a gravity simulation at four sizes. 95% of its time goes into `nbody/forces.py:accelerations`, which computes the pull on every body from every other body, one body at a time, in float64.

`cuda_ports/nbody_forces_accelerations.py` is the GPU port, written with CuPy. It computes all pairs at once on the device.

## Reproduce

```sh
pip install git+https://github.com/Abelo9996/cuda-anything "cupy-cuda13x[ctk]"   # pick the CuPy build for your CUDA version
cd examples/nbody

cuda-anything scan -- python run.py
cuda-anything record nbody.forces:accelerations -- python run.py
cuda-anything verify nbody.forces:accelerations
cuda-anything bench nbody.forces:accelerations
cuda-anything enable nbody.forces:accelerations
cuda-anything app -- python run.py
```

## Measured

NVIDIA RTX 4060 (8 GB), Ryzen 7 5700X, Windows 11, Python 3.13, NumPy 2.5, CuPy 14.2. Full transcript: [`docs/assets/demo.txt`](../../docs/assets/demo.txt).

| | original | port | |
|---|---|---|---|
| the function, 20 recorded calls | 2.85 s | 98 ms | 29.2x |
| the whole program, startup included | 4.84 s | 0.97 s | 5.0x |

380,840 float64 values compared, largest relative error 1.1e-11. The port wins at every recorded input size, from 64 bodies up.

The port needs memory proportional to the square of the number of bodies. At 4,096 bodies that is about 400 MB on the device.
