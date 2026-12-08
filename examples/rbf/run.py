import cuda_anything

cuda_anything.activate()

from kernels.regression import run

if __name__ == "__main__":
    for n, gamma, error in run():
        print(f"n={n:5d}  best gamma={gamma:<5}  error={error:.4f}")
