import cuda_anything

cuda_anything.activate()

from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.manifold import MDS


def main():
    digits = load_digits().data
    small_roll, _ = make_swiss_roll(n_samples=1000, random_state=0)
    large_roll, _ = make_swiss_roll(n_samples=3000, random_state=0)
    for name, data in (("swiss roll", small_roll), ("digits", digits), ("swiss roll", large_roll)):
        mds = MDS(n_components=2, n_init=1, init="random", max_iter=300, random_state=0)
        mds.fit_transform(data)
        print(f"{name:10s} samples={len(data):4d} iterations={mds.n_iter_:3d} stress={mds.stress_:.6g}")


if __name__ == "__main__":
    main()
