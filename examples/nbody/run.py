import cuda_anything

cuda_anything.activate()

from nbody.sim import run

if __name__ == "__main__":
    for n, energy in run():
        print(f"n={n:5d}  kinetic energy={energy:.6f}")
