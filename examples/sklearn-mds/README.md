# sklearn-mds: a slow function inside scikit-learn, ported without forking it

Multidimensional scaling in scikit-learn is known to be slow. Each of its up to 300 iterations rebuilds several matrices of size samples by samples with NumPy. This example moves that loop, the private function `sklearn.manifold._mds._smacof_single`, to the GPU. scikit-learn itself is not touched: the port lives in this folder, and `cuda_anything.activate()` swaps it in when scikit-learn is imported.

The program, [`run.py`](run.py), is ordinary user code. It calls `MDS(...).fit_transform(...)` on scikit-learn's digits dataset and on two swiss rolls.

It shows three things the smaller examples do not:

- **Finding the function.** The program's own code is one line. `scan` follows the time from `run.py:main` down into scikit-learn, skips the two public functions that are wrapped by decorators, and stops at the last function that still holds most of the run.
- **Inputs with rules.** The function insists on a symmetric matrix, so the usual re-check with shuffled data would be rejected by the original itself. `verify` notices and reorders rows and columns together instead, which keeps the matrix symmetric and still gives the port data it has never seen.
- **Hidden state.** The function draws its starting layout from the random generator it is handed. The port draws the same numbers on the host, so the generator is left in the same state and the results line up.

## Replay the saved result on a CPU

From the root of a cuda-anything checkout in an activated Python environment, run

```sh
python -m pip install .
cd examples/sklearn-mds
cuda-anything report --out report
```

The [saved RTX 4060 lock](cuda-anything.lock) records 26,485,428 compared values. The report command renders those measurements into `report/cuda-anything-report.md` and the SVG shown below. The [transcript](../../docs/assets/demo-rtx4060-sklearn-mds.txt) records 26,481,624 compared values.

![scikit-learn MDS on the RTX 4060 from the saved lock, 26,485,428 compared values](cuda-anything-card.svg)

## Measure on an NVIDIA GPU

Start from the repository root in an activated environment with a compatible CuPy build.

```sh
python -m pip install . "cupy-cuda13x[ctk]" scikit-learn==1.9.1
cd examples/sklearn-mds

cuda-anything scan -- python run.py
cuda-anything record sklearn.manifold._mds:_smacof_single -- python run.py
cuda-anything verify sklearn.manifold._mds:_smacof_single
cuda-anything bench sklearn.manifold._mds:_smacof_single
cuda-anything enable sklearn.manifold._mds:_smacof_single
cuda-anything app -- python run.py
```

## Measured

NVIDIA RTX 4060 (8 GB), Ryzen 7 5700X, Windows 11, Python 3.13, NumPy 2.5, CuPy 14.2, scikit-learn 1.9.1. Transcript: [`docs/assets/demo-rtx4060-sklearn-mds.txt`](../../docs/assets/demo-rtx4060-sklearn-mds.txt).

| | original | port | |
|---|---|---|---|
| the function, 3 recorded calls | 39.90 s | 2.94 s | 13.6x |
| the whole program, startup included | 41.29 s | 5.21 s | 7.9x |

26,481,624 float64 values compared across the layouts, the stress values and the arguments after the call, on the 3 recorded calls and on 3 reordered ones. The largest relative error was 3.9e-09 and the largest absolute error 2.2e-06, on stress values of around 10 to the 8. The program prints the same iteration counts and stress either way.

What `scan` printed:

```
#  target       share  time     calls  per call  note
-  -----------  -----  -------  -----  --------  ----
1  run.py:main  95%    39.65 s  1      39.65 s

Most of run.py:main is spent inside an installed package:
    target                                   share  time     calls  note
--  ---------------------------------------  -----  -------  -----  ----------------------------------------
    sklearn.manifold._mds:MDS.fit_transform  95%    39.64 s  3      wrapped by a decorator, cannot be ported
    sklearn.manifold._mds:smacof             95%    39.52 s  3      wrapped by a decorator, cannot be ported
->  sklearn.manifold._mds:_smacof_single     95%    39.49 s  3
```

The port covers metric MDS on float64 input, which is what `MDS` runs by default. Non-metric MDS and anything else call the original. A port is tied to the exact source of the function it replaces, so with another scikit-learn version it is ignored until it is verified again.
