"""GPU port of sklearn.manifold._mds:_smacof_single (scikit-learn 1.9.1).

One SMACOF run: every iteration builds a few n by n matrices from the current
layout. The original does that with NumPy on the host. Here the matrices stay
on the device for the whole run and only one number per iteration, the stress,
comes back to decide when to stop.

Only metric MDS is ported. Non-metric MDS fits an isotonic regression in every
iteration, which scikit-learn does in compiled host code, so it runs the
original.
"""

import cupy as cp
import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_symmetric


def _original(*args, **kwargs):
    import sklearn.manifold._mds as module

    function = module._smacof_single
    function = getattr(function, "__cuda_anything_original__", function)
    return function(*args, **kwargs)


def _distances(X):
    # Same formula as sklearn.metrics.euclidean_distances for one float64 matrix.
    squares = (X * X).sum(axis=1)
    d = X @ X.T
    d *= -2
    d += squares[:, None]
    d += squares[None, :]
    cp.maximum(d, 0, out=d)
    cp.fill_diagonal(d, 0)
    return cp.sqrt(d, out=d)


def _smacof_single(
    dissimilarities,
    metric=True,
    n_components=2,
    init=None,
    max_iter=300,
    verbose=0,
    eps=1e-06,
    random_state=None,
    normalized_stress=False,
):
    plain = isinstance(dissimilarities, np.ndarray) and dissimilarities.dtype == np.float64
    if init is not None:
        plain = plain and isinstance(init, np.ndarray) and init.dtype == np.float64
    if not metric or verbose or not plain or max_iter < 1:
        return _original(dissimilarities, metric, n_components, init, max_iter, verbose, eps, random_state, normalized_stress)

    dissimilarities = check_symmetric(dissimilarities, raise_exception=True)
    n_samples = dissimilarities.shape[0]
    random_state = check_random_state(random_state)
    if init is None:
        # Drawn on the host, from the caller's generator, so the starting layout is the original's.
        X = random_state.uniform(size=n_samples * n_components)
        X = X.reshape((n_samples, n_components))
    else:
        n_components = init.shape[1]
        if n_samples != init.shape[0]:
            raise ValueError("init matrix should be of shape (%d, %d)" % (n_samples, n_components))
        X = init

    disparities = cp.asarray(dissimilarities)
    X = cp.asarray(X)
    diagonal = cp.arange(n_samples)
    distances = _distances(X)
    old_stress = None
    for it in range(max_iter):
        distances[distances == 0] = 1e-5
        ratio = disparities / distances
        B = -ratio
        B[diagonal, diagonal] += ratio.sum(axis=1)
        X = 1.0 / n_samples * (B @ X)

        distances = _distances(X)
        gap = distances - disparities
        gap *= gap
        stress = float(gap.sum()) / 2
        if old_stress is not None:
            sum_squared_distances = float((distances * distances).sum())
            if ((old_stress - stress) / (sum_squared_distances / 2)) < eps:
                break
        old_stress = stress

    stress = np.float64(stress)
    if normalized_stress:
        sum_squared_distances = float((distances * distances).sum())
        stress = np.sqrt(stress / (sum_squared_distances / 2))
    return cp.asnumpy(X), stress, it + 1
