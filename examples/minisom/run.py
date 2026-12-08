import cuda_anything

cuda_anything.activate()

import numpy as np

from minisom import MiniSom


def main():
    rng = np.random.default_rng(0)
    for n_samples, side in ((500, 8), (2000, 12), (6000, 20), (20000, 30)):
        data = rng.normal(size=(n_samples, 16))
        som = MiniSom(side, side, 16, sigma=1.5, learning_rate=0.5, random_seed=1)
        som.train_batch_offline(data, 5)
        print(f"samples={n_samples:5d} map={side}x{side} quantization error={som.quantization_error(data):.6f}")


if __name__ == "__main__":
    main()
