"""Distribution metrics in a frozen, domain-trained feature space.

These are NOT Inception FID/KID. MMD is the unbiased degree-3 polynomial
estimator; negative finite-sample estimates are legitimate and never clipped.
"""

import numpy as np
from scipy.spatial.distance import cdist


def frechet_distance(real, fake):
    real, fake = np.asarray(real, dtype=np.float64), np.asarray(fake, dtype=np.float64)
    if min(len(real), len(fake)) < 2:
        raise ValueError("At least two samples required")
    m1, m2 = real.mean(0), fake.mean(0)
    c1, c2 = np.atleast_2d(np.cov(real, rowvar=False)), np.atleast_2d(np.cov(fake, rowvar=False))
    eigenvalues, vectors = np.linalg.eigh(c1)
    root = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    product = root @ c2 @ root
    trace_root = np.sqrt(np.maximum(np.linalg.eigvalsh((product + product.T) / 2), 0)).sum()
    return float(max(0.0, (m1 - m2) @ (m1 - m2) + np.trace(c1) + np.trace(c2) - 2 * trace_root))


def polynomial_mmd(real, fake):
    real, fake = np.asarray(real, dtype=np.float64), np.asarray(fake, dtype=np.float64)
    m, n, d = len(real), len(fake), real.shape[1]
    if min(m, n) < 2:
        raise ValueError("At least two samples required")
    xx = (real @ real.T / d + 1) ** 3
    yy = (fake @ fake.T / d + 1) ** 3
    xy = (real @ fake.T / d + 1) ** 3
    return float(
        (xx.sum() - np.trace(xx)) / (m * (m - 1))
        + (yy.sum() - np.trace(yy)) / (n * (n - 1))
        - 2 * xy.mean()
    )


def manifold_precision_recall(real, fake, k=3):
    if min(len(real), len(fake)) <= k:
        raise ValueError("Need more samples than k")
    rr = cdist(real, real)
    ff = cdist(fake, fake)
    rf = cdist(real, fake)
    # Self-distance occupies rank 0.
    radius_r = np.partition(rr, k, axis=1)[:, k]
    radius_f = np.partition(ff, k, axis=1)[:, k]
    precision = (rf <= radius_r[:, None]).any(axis=0).mean()
    recall = (rf <= radius_f[None, :]).any(axis=1).mean()
    return float(precision), float(recall)


def summarize_interval(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "quantiles95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def distribution_metrics(real, fake, seed=123, repeats=50, subset=500):
    rng = np.random.default_rng(seed)
    n = min(subset, len(real), len(fake))
    estimates = [
        polynomial_mmd(
            real[rng.choice(len(real), n, replace=False)],
            fake[rng.choice(len(fake), n, replace=False)],
        )
        for _ in range(repeats)
    ]
    # Bootstrap CI for empirical FD; finite-sample bias remains.
    fd_bootstrap = [
        frechet_distance(
            real[rng.integers(len(real), size=len(real))],
            fake[rng.integers(len(fake), size=len(fake))],
        )
        for _ in range(repeats)
    ]
    p, r = manifold_precision_recall(real, fake)
    return {
        "feature_fd": frechet_distance(real, fake),
        "feature_fd_bootstrap_ci95": summarize_interval(fd_bootstrap)["quantiles95"],
        "feature_polynomial_mmd": {
            **{k: v for k, v in summarize_interval(estimates).items() if k != "quantiles95"},
            "subset_quantiles95": summarize_interval(estimates)["quantiles95"],
        },
        "feature_precision": p,
        "feature_recall": r,
    }
