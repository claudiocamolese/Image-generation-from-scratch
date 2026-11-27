import numpy as np
import pytest

from metrics import frechet_distance, manifold_precision_recall, polynomial_mmd


def test_frechet_identical_and_translated_gaussians():
    x = np.random.default_rng(0).normal(size=(100, 6))
    assert frechet_distance(x, x) == pytest.approx(0, abs=1e-10)
    assert frechet_distance(x, x + 2) == pytest.approx(24, abs=1e-9)


def test_mmd_matches_hand_computed_unbiased_estimator():
    x = np.array([[0.0], [1.0]])
    y = np.array([[2.0], [3.0]])
    xx = 1.0
    yy = 7**3
    xy = np.mean([1, 1, 3**3, 4**3])
    assert polynomial_mmd(x, y) == pytest.approx(xx + yy - 2 * xy)


def test_manifold_self_is_perfect():
    x = np.random.default_rng(0).normal(size=(20, 4))
    assert manifold_precision_recall(x, x) == (1.0, 1.0)


def test_metrics_reject_insufficient_samples():
    with pytest.raises(ValueError):
        polynomial_mmd(np.zeros((1, 3)), np.zeros((2, 3)))
