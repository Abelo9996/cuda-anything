# Port `kernels.rbf:rbf_kernel` to the GPU

Write the port in `cuda_ports/kernels_rbf_rbf_kernel.py`. Do not change the original.

## Contract

- Same function name (`rbf_kernel`) and same parameters as the original.
- Host data in, host data out. Callers pass NumPy arrays and expect NumPy arrays
  (or whatever the original returns) of the same dtype and shape. Copy to the
  GPU at the start and back at the end, inside the port.
- If the original changes an argument in place, the port must leave that
  argument in the same final state.
- Floats may differ within the tolerance. Integers, booleans, shapes, dtypes,
  NaN and infinity positions must match exactly.
- Keep the original's dtype. Do not drop float64 to float32 for speed.
- No answers copied from the recorded cases. Verification also runs inputs you
  have not seen.

## Loop

    cuda-anything verify kernels.rbf:rbf_kernel     # must pass before anything else counts
    cuda-anything bench kernels.rbf:rbf_kernel      # is it faster, and from what input size
    cuda-anything enable kernels.rbf:rbf_kernel     # only after both

A failed verify prints the first differing value and where. Fix the port, not
the tolerance.

## Recorded behavior

5 real call(s) are saved in `.cuda-anything/targets/kernels_rbf_rbf_kernel/cases`.
None of them change their arguments in place.

## The original

```python
def rbf_kernel(x, y, gamma):
    """Gaussian similarity between every row of x and every row of y.

    x: (n, d) float32, y: (m, d) float32. Returns (n, m) float32.
    Written the obvious way: one row of x at a time.
    """
    out = np.empty((x.shape[0], y.shape[0]), dtype=np.float32)
    for i in range(x.shape[0]):
        diff = y - x[i]
        out[i] = np.exp(-gamma * (diff * diff).sum(axis=1))
    return out
```
