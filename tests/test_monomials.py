from collections.abc import Callable

import numpy as np
import pytest

from ddsm.base import BaseDict
from ddsm.dicts import IdentityDict
from ddsm.dicts.monomials import BaseMonomials, KronMonomialsDict, MonomialsDict
from ddsm.estimators import gEDMD

DICTS = [
    pytest.param(lambda: MonomialsDict(degree=3), id="total_degree"),
    pytest.param(lambda: KronMonomialsDict(degree=2, basis_kind="kron_right"), id="kron_right"),
    pytest.param(lambda: KronMonomialsDict(degree=2, basis_kind="kron_left"), id="kron_left"),
]


def sample_states(dim: int, n_samples: int = 7) -> np.ndarray:
    return 0.7 * np.random.default_rng(0).normal(size=(n_samples, dim))


@pytest.mark.parametrize("make_dict", DICTS)
@pytest.mark.parametrize("dim", [1, 3])
def test_reconstruct_returns_states_in_variable_order(make_dict: Callable[[], BaseMonomials], dim: int) -> None:
    psi = make_dict()
    X = sample_states(dim)

    assert np.allclose(psi.reconstruct(psi.lift(X)), X)


@pytest.mark.parametrize("make_dict", DICTS)
@pytest.mark.parametrize("dim", [1, 3])
def test_diff_matches_finite_difference(make_dict: Callable[[], BaseMonomials], dim: int) -> None:
    psi = make_dict()
    X = sample_states(dim)
    h = 1.0e-6

    expected = np.stack(
        [(psi.lift(X + h * e) - psi.lift(X - h * e)) / (2.0 * h) for e in np.eye(dim)],
        axis=-1,
    )

    assert psi.diff(X).shape == (X.shape[0], len(psi), dim)
    assert np.allclose(psi.diff(X), expected, atol=1.0e-8)


@pytest.mark.parametrize("make_dict", [*DICTS, pytest.param(IdentityDict, id="identity")])
def test_lift_point_unchecked_matches_lift(make_dict: Callable[[], BaseDict]) -> None:
    psi = make_dict()
    X = sample_states(dim=3)

    for x, expected in zip(X, psi.lift(X), strict=True):
        assert np.allclose(psi.lift_point_unchecked(x), expected)


def test_gedmd_recovers_van_der_pol_drift() -> None:
    X = sample_states(dim=2, n_samples=200)
    dX = np.column_stack([X[:, 1], (1.0 - X[:, 0] ** 2) * X[:, 1] - X[:, 0]])

    model = gEDMD(psi_cls=MonomialsDict, psi_kwargs={"degree": 3}).fit(X, dX)

    assert np.allclose(model.predict(X), dX, atol=1.0e-8)
