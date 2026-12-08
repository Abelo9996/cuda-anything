# Port `nbody.forces:accelerations` to the GPU

Write the port in `cuda_ports/nbody_forces_accelerations.py`. Do not change the original.

## Contract

- Same function name (`accelerations`) and same parameters as the original.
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

    cuda-anything verify nbody.forces:accelerations     # must pass before anything else counts
    cuda-anything bench nbody.forces:accelerations      # is it faster, and from what input size
    cuda-anything enable nbody.forces:accelerations     # only after both

A failed verify prints the first differing value and where. Fix the port, not
the tolerance.

## Recorded behavior

20 real call(s) are saved in `.cuda-anything/targets/nbody_forces_accelerations/cases`.
None of them change their arguments in place.

## The original

```python
def accelerations(positions, masses, softening=0.05):
    """Gravitational acceleration on every body from every other body.

    positions: (n, 3) float64, masses: (n,) float64. Returns (n, 3) float64.
    Written the obvious way: one body at a time.
    """
    n = positions.shape[0]
    out = np.zeros_like(positions)
    for i in range(n):
        delta = positions - positions[i]
        dist2 = (delta * delta).sum(axis=1) + softening * softening
        inv = masses / (dist2 * np.sqrt(dist2))
        inv[i] = 0.0
        out[i] = (delta * inv[:, None]).sum(axis=0)
    return out
```
