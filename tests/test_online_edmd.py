import numpy as np
import pytest
from ddsm.dicts.monomials import KronMonomialsDict
from ddsm.estimators import EDMD, OnlineEDMD, SVDOnlineEDMD
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import parametrize_with_checks

KRON = {
    "psix_cls": KronMonomialsDict,
    "psix_kwargs": {"degree": 2},
    "psiy_cls": KronMonomialsDict,
    "psiy_kwargs": {"degree": 2},
}
N_LIFTED = 9


def make_pairs(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.default_rng(0).uniform(-1.0, 1.0, size=(n_samples, 2))
    Y = np.column_stack([0.9 * X[:, 0] + 0.1 * X[:, 1] ** 2, 0.8 * X[:, 1] - 0.2 * X[:, 0] * X[:, 1]])
    return X, Y


def column_weights(n_samples: int, rho: float, n_init: int) -> np.ndarray:
    """Weights of the columns when the first `n_init` samples are weighted equally."""
    return rho ** np.minimum(np.arange(n_samples - 1, -1, -1), n_samples - n_init)


def weighted_least_squares(X: np.ndarray, Y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    psi = KronMonomialsDict(degree=2)
    w = weights[:, np.newaxis]
    return np.linalg.lstsq(psi.lift(X) * w, psi.lift(Y) * w)[0]


@parametrize_with_checks([OnlineEDMD(), SVDOnlineEDMD()])
def test_sklearn_compatibility(estimator, check) -> None:
    check(estimator)


@pytest.mark.parametrize("column_rho", [1.0, 0.97])
@pytest.mark.parametrize("symmetrize", [False, True])
def test_online_edmd_batch_init_matches_weighted_least_squares(column_rho: float, symmetrize: bool) -> None:
    X, Y = make_pairs(60)
    # rho of OnlineEDMD weights the cost, i.e. the square of the column weight.
    model = OnlineEDMD(**KRON, rho=column_rho**2, init="batch", symmetrize=symmetrize)

    model.fit(X[:20], Y[:20]).partial_fit(X[20:], Y[20:])

    expected = weighted_least_squares(X, Y, column_weights(60, column_rho, n_init=20))
    assert np.allclose(model.K_, expected, atol=1.0e-7)
    assert model.n_samples_seen_ == 60


def test_online_edmd_identity_init_converges_to_weighted_least_squares() -> None:
    X, Y = make_pairs(200)
    model = OnlineEDMD(**KRON, rho=0.97**2, alpha=1.0e8)

    model.fit(X[:5], Y[:5]).partial_fit(X[5:], Y[5:])

    expected = weighted_least_squares(X, Y, column_weights(200, 0.97, n_init=1))
    assert np.allclose(model.K_, expected, atol=1.0e-5)


def test_online_edmd_batch_init_requires_full_rank() -> None:
    X, Y = make_pairs(N_LIFTED - 1)
    with pytest.raises(np.linalg.LinAlgError, match="rank 9"):
        OnlineEDMD(**KRON, init="batch").fit(X, Y)


@pytest.mark.parametrize("column_rho", [1.0, 0.97])
def test_svd_online_edmd_matches_weighted_least_squares(column_rho: float) -> None:
    X, Y = make_pairs(60)
    weights = column_weights(60, column_rho, n_init=20)

    model = SVDOnlineEDMD(**KRON, rho=column_rho).fit(X[:20], Y[:20]).partial_fit(X[20:], Y[20:])

    weighted = KronMonomialsDict(degree=2).lift(X) * weights[:, np.newaxis]
    assert np.allclose(model.K_, weighted_least_squares(X, Y, weights), atol=1.0e-8)
    assert np.allclose(model.singular_values_, np.linalg.svd(weighted, compute_uv=False), rtol=1.0e-9)


def test_svd_online_edmd_rank_is_bounded_by_initial_data() -> None:
    X, Y = make_pairs(40)
    model = SVDOnlineEDMD(**KRON, rho=0.97).fit(X[:4], Y[:4]).partial_fit(X[4:], Y[4:])

    assert model.U_.shape == (N_LIFTED, 4)
    assert model.singular_values_.shape == (4,)


@pytest.mark.parametrize("criterion", ["relative", "absolute"])
def test_svd_online_edmd_threshold_determines_rank(criterion: str) -> None:
    X, Y = make_pairs(20)
    sigma = np.linalg.svd(KronMonomialsDict(degree=2).lift(X), compute_uv=False)
    threshold = np.sqrt(sigma[4] * sigma[5])
    if criterion == "relative":
        threshold /= sigma[0]

    model = SVDOnlineEDMD(**KRON, criterion=criterion, threshold=threshold).fit(X, Y)

    assert np.allclose(model.singular_values_, sigma[:5])


@pytest.mark.parametrize(
    "params",
    [
        {"criterion": "none"},
        {"criterion": "relative"},
        {"criterion": "cumulative", "threshold": 1.0 - 1.0e-12},
        {"criterion": "energy", "threshold": 1.0 - 1.0e-14},
    ],
)
def test_svd_online_edmd_accepts_all_criteria(params: dict[str, object]) -> None:
    X, Y = make_pairs(60)

    model = SVDOnlineEDMD(**KRON, **params).fit(X[:20], Y[:20]).partial_fit(X[20:], Y[20:])

    assert np.allclose(model.predict(X), EDMD(**KRON).fit(X, Y).predict(X), atol=1.0e-6)


@pytest.mark.parametrize("params", [{}, {"criterion": "relative", "threshold": 1.0e-10}])
def test_svd_online_edmd_discards_redundant_directions(params: dict[str, object]) -> None:
    X, Y = make_pairs(60)
    # The third variable is a linear combination, so the lifted data have rank 3.
    X = np.column_stack([X, X[:, 0] + X[:, 1]])
    model = SVDOnlineEDMD(**params).fit(X[:20], Y[:20])

    model.partial_fit(X[20:], Y[20:])

    assert model.singular_values_.shape == (3,)
    assert np.allclose(model.predict(X), EDMD().fit(X, Y).predict(X), atol=1.0e-8)


@pytest.mark.parametrize("criterion", ["relative", "absolute"])
def test_svd_online_edmd_zero_threshold_discards_exact_zeros(criterion: str) -> None:
    X, Y = make_pairs(20)
    X = np.column_stack([X, np.zeros(20)])

    model = SVDOnlineEDMD(criterion=criterion, threshold=0.0).fit(X, Y)

    assert np.all(model.singular_values_ > 0.0)
    assert np.all(np.isfinite(model.K_))


@pytest.mark.parametrize("model", [OnlineEDMD(**KRON, init="batch"), SVDOnlineEDMD(**KRON)])
def test_without_forgetting_matches_edmd(model: EDMD) -> None:
    X, Y = make_pairs(60)
    batch = EDMD(**KRON).fit(X, Y)

    model.fit(X[:20], Y[:20]).partial_fit(X[20:], Y[20:])

    assert np.allclose(model.right_K, batch.right_K, atol=1.0e-8)
    assert np.allclose(model.left_K, batch.left_K, atol=1.0e-8)
    assert np.allclose(model.predict(X), batch.predict(X), atol=1.0e-8)


@pytest.mark.parametrize("cls", [OnlineEDMD, SVDOnlineEDMD])
def test_update_unchecked_matches_partial_fit(cls: type[EDMD]) -> None:
    X, Y = make_pairs(40)
    by_update = cls(**KRON, rho=0.95).fit(X[:20], Y[:20])
    by_partial_fit = cls(**KRON, rho=0.95).partial_fit(X[:20], Y[:20])

    for x, y in zip(X[20:], Y[20:], strict=True):
        by_update.update_unchecked(x, y)
    by_partial_fit.partial_fit(X[20:], Y[20:])

    assert np.allclose(by_update.K_, by_partial_fit.K_)
    assert by_update.n_samples_seen_ == by_partial_fit.n_samples_seen_ == 40


@pytest.mark.parametrize("cls", [OnlineEDMD, SVDOnlineEDMD])
def test_fit_discards_previous_state(cls: type[EDMD]) -> None:
    X, Y = make_pairs(40)
    model = cls(**KRON).fit(X, -Y)

    model.fit(X[:20], Y[:20])

    assert np.allclose(model.K_, cls(**KRON).fit(X[:20], Y[:20]).K_)
    assert model.n_samples_seen_ == 20


@pytest.mark.parametrize("cls", [OnlineEDMD, SVDOnlineEDMD])
def test_invalid_usage_is_rejected(cls: type[EDMD]) -> None:
    X, Y = make_pairs(20)
    with pytest.raises(NotFittedError):
        cls(**KRON).update_unchecked(X[0], Y[0])
    with pytest.raises(ValueError, match="rho"):
        cls(**KRON, rho=1.5).fit(X, Y)
    with pytest.raises(ValueError, match="fitted with 2 targets"):
        cls(**KRON).fit(X, Y).partial_fit(X, Y[:, 0])


@pytest.mark.parametrize("params", [{"init": "unknown"}, {"alpha": 0.0}, {"alpha": np.nan}, {"alpha": np.inf}])
def test_online_edmd_rejects_invalid_parameters(params: dict[str, object]) -> None:
    X, Y = make_pairs(20)
    with pytest.raises(ValueError):
        OnlineEDMD(**KRON, **params).fit(X, Y)



@pytest.mark.parametrize(
    "params",
    [
        {"criterion": "unknown", "threshold": 0.1},
        {"criterion": "relative", "threshold": -1.0},
        {"criterion": "none", "threshold": 1.0e-8},
        {"threshold": 1.0e-8},
    ],
)
def test_svd_online_edmd_rejects_invalid_parameters(params: dict[str, object]) -> None:
    X, Y = make_pairs(20)
    with pytest.raises(ValueError):
        SVDOnlineEDMD(**KRON, **params).fit(X, Y)


def test_svd_online_edmd_keeps_exact_zeros_without_dividing_by_them() -> None:
    X = np.zeros((4, 1))
    y = np.array([1., 3., 5., 7.])
    model = SVDOnlineEDMD(criterion="none")
    with np.errstate(divide="raise", invalid="raise"):
        model.fit(X[:2], y[:2])
        assert model.singular_values_[-1] == 0.0
        np.testing.assert_allclose(model.predict(X), 2.0)
        model.partial_fit(X[2:], y[2:])
        assert model.singular_values_[-1] == 0.0
        np.testing.assert_allclose(model.predict(X), 4.0)
