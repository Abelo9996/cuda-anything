import numpy as np

from .rbf import rbf_kernel


def make_data(n, d=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    weights = rng.normal(size=d).astype(np.float32)
    y = np.tanh(x @ weights) + 0.1 * rng.normal(size=n).astype(np.float32)
    return x, y.astype(np.float32)


def smooth(x, y, gamma):
    """Kernel-weighted average of y around every point of x (Nadaraya-Watson)."""
    k = rbf_kernel(x, x, gamma)
    return (k @ y) / k.sum(axis=1)


def run(sizes=(32, 128, 512, 2048, 6000), gammas=(0.01, 0.02, 0.05, 0.1, 0.2)):
    """Try several kernel widths at several data sizes and report the best width for each size."""
    best = []
    for n in sizes:
        x, y = make_data(n, seed=n)
        errors = [float(np.mean((smooth(x, y, gamma) - y) ** 2)) for gamma in gammas]
        best.append((n, gammas[int(np.argmin(errors))], min(errors)))
    return best
