import numpy as np

from .forces import accelerations, kinetic_energy


def make_system(n, seed=0):
    rng = np.random.default_rng(seed)
    positions = rng.normal(size=(n, 3)) * n ** (1 / 3)  # keep the density the same at every size
    velocities = rng.normal(scale=0.1, size=(n, 3))
    masses = rng.uniform(0.5, 1.5, size=n)
    return positions, velocities, masses


def step(positions, velocities, masses, dt):
    """One leapfrog step. Updates positions and velocities in place."""
    velocities += 0.5 * dt * accelerations(positions, masses)
    positions += dt * velocities
    velocities += 0.5 * dt * accelerations(positions, masses)


def run(sizes=(64, 256, 1024, 4096), steps=4, dt=0.01):
    energies = []
    for n in sizes:
        positions, velocities, masses = make_system(n, seed=n)
        for _ in range(steps):
            step(positions, velocities, masses, dt)
        energies.append((n, kinetic_energy(velocities, masses)))
    return energies
