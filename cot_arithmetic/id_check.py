"""Checks your twonn() on data where the true intrinsic dimension is known, then on our real inputs.

Run from the repo root:  python3 -m cot_arithmetic.id_check
"""
import numpy as np

from cot_arithmetic.intrinsic_dim import twonn

rng = np.random.default_rng(0)


def embed(low, ambient=10, noise=0.0):
    """Put low-dimensional points into a higher-dimensional space (rotated, so it is not axis-aligned)."""
    X = np.zeros((len(low), ambient))
    X[:, :low.shape[1]] = low
    Q, _ = np.linalg.qr(rng.normal(size=(ambient, ambient)))
    return X @ Q + noise * rng.normal(size=X.shape)


def toy(kind, n=2000):
    if kind == "line":
        return embed(rng.uniform(0, 1, (n, 1))), 1
    if kind == "circle":
        t = rng.uniform(0, 2 * np.pi, n)
        return embed(np.c_[np.cos(t), np.sin(t)]), 1
    if kind == "plane":
        return embed(rng.uniform(0, 1, (n, 2))), 2
    if kind == "cube":
        return embed(rng.uniform(0, 1, (n, 3))), 3
    if kind == "noisy plane":
        return embed(rng.uniform(0, 1, (n, 2)), noise=0.01), 2
    raise ValueError(kind)


def real_inputs(n=2000):
    """Addition problems (a, b) in two representations. Duplicate problems are removed."""
    pairs = np.unique(rng.integers(0, 1000, (n, 2)), axis=0)
    as_numbers = pairs.astype(float)                                              # 2 numbers per problem
    as_digits = np.array([[int(c) for c in f"{a:03d}{b:03d}"] for a, b in pairs], float)  # 6 digits per problem
    return {"(a, b) as two numbers": as_numbers, "(a, b) as six digits": as_digits}


def main():
    print("Toy data (true dimension known):")
    for kind in ["line", "circle", "plane", "cube", "noisy plane"]:
        X, true = toy(kind)
        try:
            est = [twonn(toy(kind)[0]) for _ in range(3)]
            print(f"  {kind:12s} true {true}   your estimates {[round(float(e), 2) for e in est]}")
        except NotImplementedError as e:
            print(f"  twonn is not written yet ({e})")
            return
    print("\nOur inputs (what is d here?):")
    for name, X in real_inputs().items():
        est = [twonn(real_inputs()[name]) for _ in range(3)]
        print(f"  {name:24s} {[round(float(e), 2) for e in est]}")


if __name__ == "__main__":
    main()
