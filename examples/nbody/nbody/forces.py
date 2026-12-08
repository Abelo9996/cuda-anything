import numpy as np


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


def kinetic_energy(velocities, masses):
    return float(0.5 * (masses * (velocities * velocities).sum(axis=1)).sum())
