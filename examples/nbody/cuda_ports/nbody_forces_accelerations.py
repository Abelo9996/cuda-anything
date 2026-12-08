"""GPU port of nbody.forces:accelerations. See nbody_forces_accelerations.TASK.md for the contract."""

import cupy as cp


def accelerations(positions, masses, softening=0.05):
    p = cp.asarray(positions)
    m = cp.asarray(masses)
    delta = p[None, :, :] - p[:, None, :]
    dist2 = (delta * delta).sum(axis=2) + softening * softening
    inv = m[None, :] / (dist2 * cp.sqrt(dist2))
    cp.fill_diagonal(inv, 0.0)
    return cp.asnumpy((delta * inv[:, :, None]).sum(axis=1))
