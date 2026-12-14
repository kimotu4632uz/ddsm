from __future__ import annotations

import numpy as np
import pytest
from ddsm.dicts.monomials import KronMonomialsDict

from ddsm.estimators import EDMD, SVDEDMD
from ddsm.utils.weights import forgetting_weights
from sklearn.base import clone
from sklearn.linear_model import Lasso, Ridge
from sklearn.utils.estimator_checks import parametrize_with_checks
from ddsm.dicts import IdentityDict


@parametrize_with_checks([EDMD(), SVDEDMD()])
def test_sklearn_compatibility(estimator, check):
    check(estimator)


class LinearDict(IdentityDict):
    """Use the unmodified matrices for diagonal SVD tests."""

    def lift(self, X):
        return X

    def reconstruct(self, X):
        return X


LINEAR = dict(psix_cls=LinearDict, psiy_cls=LinearDict)


def make_pairs(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.default_rng(0).uniform(-1.0, 1.0, size=(n_samples, 2))
    Y = np.column_stack([0.9 * X[:, 0] + 0.1 * X[:, 1] ** 2, 0.8 * X[:, 1] - 0.2 * X[:, 0] * X[:, 1]])
    return X, Y


def test_forgetting_weights_matches_definition() -> None:
    rho = 0.9
    np.testing.assert_allclose(forgetting_weights(4, rho), [rho**3, rho**2, rho, 1.0])
    np.testing.assert_allclose(forgetting_weights(5, rho, n_init=2), [rho**3, rho**3, rho**2, rho, 1.0])
    np.testing.assert_allclose(forgetting_weights(3, None), np.ones(3))


@pytest.mark.parametrize("estimator", [EDMD, SVDEDMD])
@pytest.mark.parametrize("rho", [None, 0.97])
def test_weighted_batch_edmd_matches_least_squares(estimator, rho: float | None) -> None:
    psi = KronMonomialsDict(degree=2)
    X, Y = make_pairs(60)
    weights = forgetting_weights(60, rho)

    model = estimator(KronMonomialsDict, {"degree": 2}, KronMonomialsDict, {"degree": 2})
    operator = clone(model).fit(X, Y, sample_weight=weights**2).left_K

    w = weights[:, np.newaxis]
    expected = np.linalg.lstsq(psi.lift(X) * w, psi.lift(Y) * w)[0].T
    np.testing.assert_allclose(operator, expected, atol=1e-9)


@pytest.mark.parametrize("estimator", [EDMD, SVDEDMD])
@pytest.mark.parametrize("weight", [[1], [0, 0], [1, -1], [np.nan, 1], [1, np.inf], [[1], [2]]])
def test_invalid_weight(estimator, weight):
    with pytest.raises(ValueError, match="sample_weight"):
        estimator().fit(np.eye(2), np.eye(2), sample_weight=weight)


@pytest.mark.parametrize("estimator", [EDMD, SVDEDMD])
def test_weighted_scalar_target(estimator):
    x, y = make_pairs(20)
    model = estimator(**LINEAR).fit(x, y[:, 0], sample_weight=[1] * 19 + [0])
    expected = np.linalg.lstsq(x[:-1], y[:-1, 0], rcond=None)[0]
    np.testing.assert_allclose(model.predict(x), x @ expected)
    np.testing.assert_allclose(model.right_K, expected[:, None])


@pytest.mark.parametrize("name,regressor", [("ridge", Ridge), ("lasso", Lasso)])
def test_regression_weights(name, regressor):
    x, y = make_pairs(30)
    weights = np.linspace(0, 1, len(x))
    kwargs = dict(alpha=0.01, fit_intercept=False)
    model = EDMD(**LINEAR, reg=name, reg_kwargs=kwargs).fit(x, y, sample_weight=weights)
    ref = regressor(**kwargs).fit(x, y, sample_weight=weights)
    np.testing.assert_allclose(model.left_K, ref.coef_)


@pytest.mark.parametrize("params", [
    {"criterion": "relative", "threshold": -1},
    {"criterion": "frobenius", "threshold": np.nan},
    {"pinv_rtol": -1}, {"pinv_rtol": np.inf},
])
def test_invalid_svd_params(params):
    with pytest.raises(ValueError):
        SVDEDMD(**params).fit(np.eye(2), np.eye(2))


@pytest.mark.parametrize("criterion", ["frobenius", "relative"])
def test_truncate_both_sides(criterion):
    x = np.diag([10., 1., 0.1])
    y = np.diag([1., 0.1, 10.])
    model = SVDEDMD(**LINEAR, criterion=criterion, threshold=0.05).fit(x, y)
    np.testing.assert_allclose(model.left_K, np.diag([0.1, 0., 0.]), atol=1e-14)


def test_input_pseudoinverse_cutoff_and_zero_matrix():
    x = np.diag([10., 1., 0.1])
    model = SVDEDMD(**LINEAR, pinv_rtol=0.05).fit(x, np.eye(3))
    np.testing.assert_allclose(model.left_K, np.diag([0.1, 1., 0.]))
    model = SVDEDMD(**LINEAR, criterion="frobenius", threshold=0.01).fit(np.zeros_like(x), x)
    np.testing.assert_array_equal(model.left_K, np.zeros_like(x))


@pytest.mark.parametrize("criterion, rank", [("frobenius", 3), ("relative", 1)])
def test_svd_uses_only_the_selected_criterion(criterion, rank):
    x = np.diag([1., 0.095, 0.09, 0.085])
    original = x.copy()
    model = SVDEDMD(**LINEAR, criterion=criterion, threshold=0.1).fit(x, x)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_allclose(model.left_K, np.diag([1.] * rank + [0.] * (4 - rank)))


@pytest.mark.parametrize("rho", [None, 0.95])
def test_forgetting_weights_preserves_float32(rho):
    weights = forgetting_weights(6, rho, n_init=2, dtype=np.float32)
    assert weights.dtype == np.float32
    np.testing.assert_allclose(weights, forgetting_weights(6, rho, n_init=2), rtol=1e-6)
