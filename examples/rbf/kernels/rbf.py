import numpy as np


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
