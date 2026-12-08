"""GPU port of minisom:MiniSom.train_batch_offline.

The original visits one sample at a time: find its best matching unit, build a
Gaussian around it, add to two accumulators. Here every sample of an iteration
is handled at once on the device.

Everything the original leaves behind on the object is reproduced: the trained
weights, and the activation map of the last sample it looked at.
"""

import cupy as cp
import numpy as np

CHUNK_BYTES = 256 * 1024 * 1024


def _original(som, data, num_iteration, verbose):
    function = type(som).__dict__["train_batch_offline"]
    function = getattr(function, "__cuda_anything_original__", function)
    return function(som, data, num_iteration, verbose)


def train_batch_offline(self, data, num_iteration, verbose=False):
    # Only the default distance and neighborhood are ported. Anything else runs the original.
    if verbose or self._activation_distance != self._euclidean_distance or self.neighborhood != self._gaussian:
        return _original(self, data, num_iteration, verbose)
    self._check_iteration_number(num_iteration)
    self._check_input_len(data)

    host = np.asarray(data)
    if host.shape[0] == 0:
        return _original(self, data, num_iteration, verbose)
    x = cp.asarray(host, dtype=cp.float64)
    n_x, n_y, dim = self._weights.shape
    weights = cp.asarray(self._weights).reshape(n_x * n_y, dim)
    grid_x = cp.asarray(self._xx.T).reshape(-1)
    grid_y = cp.asarray(self._yy.T).reshape(-1)
    rows = max(1, CHUNK_BYTES // (n_x * n_y * dim * 8))
    last_activation = None

    for iteration in range(num_iteration):
        learning_rate = self._learning_rate_decay_function(self._learning_rate, iteration, num_iteration)
        sigma = self._sigma_decay_function(self._sigma, iteration, num_iteration)
        d = 2 * sigma * sigma

        winners = cp.empty(x.shape[0], dtype=cp.int64)
        for start in range(0, x.shape[0], rows):
            block = x[start : start + rows]
            diff = block[:, None, :] - weights[None, :, :]
            distance = cp.sqrt((diff * diff).sum(axis=2))
            winners[start : start + rows] = distance.argmin(axis=1)
            last_activation = distance[-1]

        ax = cp.exp(-cp.power(grid_x[None, :] - grid_x[winners][:, None], 2) / d)
        ay = cp.exp(-cp.power(grid_y[None, :] - grid_y[winners][:, None], 2) / d)
        g = ax * ay
        numerator = g.T @ x
        denominator = g.sum(axis=0)

        safe = cp.where(denominator > 0, denominator, 1.0)
        new_weights = numerator / safe[:, None]
        mask = denominator > 0
        weights[mask] = (1 - learning_rate) * weights[mask] + learning_rate * new_weights[mask]

    self._weights[...] = cp.asnumpy(weights).reshape(n_x, n_y, dim)
    self._activation_map = cp.asnumpy(last_activation).reshape(n_x, n_y)
