import numpy as np
import pytest

from ddsm.utils.svd import trunc_svd, regularized_pinv_values, validate_trunc_svd_params


def matrix_with_singular_values(sigma: list[float], n_cols: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    u = np.linalg.qr(rng.normal(size=(len(sigma), len(sigma))))[0]
    v = np.linalg.qr(rng.normal(size=(n_cols, len(sigma))))[0]
    return (u * np.array(sigma)) @ v.T


@pytest.mark.parametrize(
    ("criterion", "threshold", "expected_rank"),
    [
        ("absolute", 0.5, 3),
        ("absolute", 5.0, 1),
        ("absolute", 0.0, 4),
        ("absolute", None, 4),
        ("relative", 0.1, 2),
        ("relative", None, 4),
        ("cumulative", None, 4),
        ("energy", None, 4),
        ("frobenius", None, 4),
    ],
)
def test_trunc_svd_rank(criterion: str, threshold: float | None, expected_rank: int) -> None:
    matrix = matrix_with_singular_values([10.0, 2.0, 0.6, 0.1])

    u, s, vt = trunc_svd(matrix, criterion=criterion, threshold=threshold, overwrite_a=False)

    assert s.size == u.shape[1] == vt.shape[0] == expected_rank


@pytest.mark.parametrize("criterion", ["relative", "absolute"])
def test_trunc_svd_zero_threshold_discards_only_exact_zeros(criterion: str) -> None:
    matrix = np.diag([3.0, 1.0e-14, 0.0])

    u, s, vt = trunc_svd(matrix, criterion=criterion, threshold=0.0)

    assert s.size == 2
    assert np.allclose((u * s) @ vt, np.diag([3.0, 1.0e-14, 0.0]), rtol=0.0, atol=1.0e-15)
    assert trunc_svd(np.diag([3.0, 1.0e-14, 0.0]), criterion=criterion, threshold=None)[1].size == 3


@pytest.mark.parametrize("threshold", [None, 0.1])
def test_trunc_svd_rejects_unknown_criterion(threshold: float | None) -> None:
    with pytest.raises(ValueError, match="unsupported SVD truncation criterion"):
        trunc_svd(np.eye(3), criterion="unknown", threshold=threshold)


@pytest.mark.parametrize("criterion", ["cumulative", "energy"])
def test_trunc_svd_fraction_criteria_accept_boundary_thresholds(criterion: str) -> None:
    matrix = matrix_with_singular_values([10.0, 2.0, 0.6])

    assert trunc_svd(matrix, criterion=criterion, threshold=0.0, overwrite_a=False)[1].size == 1
    assert trunc_svd(matrix, criterion=criterion, threshold=1.0, overwrite_a=False)[1].size == 3


@pytest.mark.parametrize(("max_rank", "expected_rank"), [(None, 3), (1, 1), (np.int64(2), 2), (5, 3)])
def test_trunc_svd_max_rank(max_rank: int | None, expected_rank: int) -> None:
    matrix = matrix_with_singular_values([10.0, 2.0, 0.6])

    assert trunc_svd(matrix, max_rank=max_rank)[1].size == expected_rank


@pytest.mark.parametrize("max_rank", [0, -1, 2.0, np.inf, True])
def test_trunc_svd_rejects_invalid_max_rank(max_rank: object) -> None:
    with pytest.raises(ValueError, match="max_rank must be a positive integer"):
        trunc_svd(np.eye(3), max_rank=max_rank)


@pytest.mark.parametrize("criterion", ["none", "numerical_rank"])
def test_trunc_svd_rejects_unused_threshold(criterion: str) -> None:
    with pytest.raises(ValueError, match="threshold is not used"):
        trunc_svd(np.eye(3), criterion=criterion, threshold=0.1)


def test_trunc_svd_relative_criterion_keeps_rank_one_for_zero_matrix() -> None:
    assert trunc_svd(np.zeros((3, 4)), criterion="relative", threshold=0.0)[1].size == 1
    with pytest.raises(ValueError, match="All singular values are zero"):
        trunc_svd(np.zeros((3, 4)), criterion="relative", threshold=1.0e-8)


@pytest.mark.parametrize("scale", [1.0, 1.0e-13, 1.0e-200, 1.0e200])
def test_trunc_svd_relative_criterion_is_scale_invariant(scale: float) -> None:
    matrix = scale * matrix_with_singular_values([10.0, 2.0, 0.6])

    assert trunc_svd(matrix, criterion="relative", threshold=0.1)[1].size == 2


def test_trunc_svd_absolute_criterion_depends_on_scale() -> None:
    matrix = matrix_with_singular_values([10.0, 2.0, 0.6])

    assert trunc_svd(matrix, criterion="absolute", threshold=0.1, overwrite_a=False)[1].size == 3
    assert trunc_svd(0.1 * matrix, criterion="absolute", threshold=0.1)[1].size == 2


@pytest.mark.parametrize(
    ("criterion", "threshold"),
    [
        *[(c, t) for c in ("relative", "absolute", "cumulative", "energy", "frobenius") for t in (-1.0, np.nan, np.inf)],
        ("relative", 1.0),
        ("absolute", 10.1),
        ("cumulative", 1.1),
        ("energy", 1.1),
        ("frobenius", 1.1),
    ],
)
def test_trunc_svd_rejects_invalid_threshold(criterion: str, threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        trunc_svd(matrix_with_singular_values([10.0, 2.0]), criterion=criterion, threshold=threshold)


@pytest.mark.parametrize("n_cols", [4, 1000])
@pytest.mark.parametrize("scale", [1.0, 1.0e-20])
def test_numerical_rank_criterion_matches_numpy_matrix_rank(n_cols: int, scale: float) -> None:
    # 1e-13 is above the threshold for 4 columns and below it for 1000 columns.
    matrix = np.zeros((4, n_cols))
    matrix[:, :4] = scale * np.diag([1.0, 1.0e-3, 1.0e-13, 1.0e-17])

    s = trunc_svd(matrix, criterion="numerical_rank", overwrite_a=False)[1]

    assert s.size == np.linalg.matrix_rank(matrix) == (3 if n_cols == 4 else 2)


def test_numerical_rank_criterion_rejects_zero_matrix() -> None:
    with pytest.raises(ValueError, match="All singular values are zero"):
        trunc_svd(np.zeros((3, 4)), criterion="numerical_rank")


def test_regularized_pinv_values_ignores_rounding_noise_by_default() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(30, 5)) @ rng.normal(size=(5, 20))
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)

    inv = regularized_pinv_values(s, matrix_size=max(matrix.shape))

    assert np.count_nonzero(inv) == 5
    assert np.allclose((vt.T * inv) @ u.T, np.linalg.pinv(matrix))


def test_regularized_pinv_values_uses_matrix_size_for_default_threshold() -> None:
    s = np.array([1.0, 1.0e-14])

    assert np.count_nonzero(regularized_pinv_values(s)) == 2
    assert np.count_nonzero(regularized_pinv_values(s, matrix_size=1000)) == 1


def test_regularized_pinv_values_respects_explicit_threshold() -> None:
    s = np.array([2.0, 1.0e-20, 0.0])

    assert np.allclose(regularized_pinv_values(s, method="none")[:2], [0.5, 1.0e20])
    assert np.allclose(regularized_pinv_values(s, method="absolute", parameter=1.0e-3), [0.5, 0.0, 0.0])


@pytest.mark.parametrize("values", [[], [0.0, 0.0]])
def test_regularized_pinv_values_handles_no_nonzero_values(values: list[float]) -> None:
    assert np.array_equal(regularized_pinv_values(np.array(values)), np.zeros(len(values)))


@pytest.mark.parametrize("threshold, rank", [(0., 2), (0.599, 2), (0.6, 1), (1., 1)])
def test_frobenius_threshold_is_inclusive(threshold, rank):
    x = np.diag([4., 3., 0.])
    u, s, vt = trunc_svd(x, criterion="frobenius", threshold=threshold, overwrite_a=False)
    assert len(s) == rank
    assert np.linalg.norm(x - (u * s) @ vt) <= threshold * np.linalg.norm(x)


def test_frobenius_small_threshold_and_rank_cap():
    x = np.diag([1., 1e-10, 1e-13])
    for cap, rank in [(None, 2), (1, 1)]:
        _, s, _ = trunc_svd(x, criterion="frobenius", threshold=1e-12, max_rank=cap, overwrite_a=False)
        assert len(s) == rank


def test_trunc_svd_preserves_input_by_default() -> None:
    matrix = np.asfortranarray([[1., 2.], [3., 4.]])
    original = matrix.copy()
    trunc_svd(matrix)
    np.testing.assert_array_equal(matrix, original)


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_trunc_svd_checks_finite_by_default(value):
    with pytest.raises(ValueError):
        trunc_svd(np.array([[value]]))


def test_invalid_criterion_is_rejected_before_svd(monkeypatch):
    monkeypatch.setattr("ddsm.utils.svd.linalg.svd", lambda *a, **kw: pytest.fail("unexpected SVD"))
    with pytest.raises(ValueError, match="criterion"):
        trunc_svd(np.eye(2), criterion="unknown")


@pytest.mark.parametrize("tol", [-1., np.nan, np.inf])
def test_invalid_pinv_tol(tol):
    with pytest.raises(ValueError, match="parameter"):
        regularized_pinv_values(np.array([1.]), method="absolute", parameter=tol)


@pytest.mark.parametrize("size", [0, -1, 1.5, True, np.bool_(True)])
def test_invalid_matrix_size(size):
    with pytest.raises(ValueError, match="matrix_size"):
        regularized_pinv_values(np.array([1.]), matrix_size=size)


@pytest.mark.parametrize("scale, rank", [(1., 2), (2., 3)])
def test_absolute_frobenius_error_uses_tail_norm(scale, rank):
    # A unit error allows one 0.8 singular value to be dropped, but not both.
    s = scale * np.array([5., 0.8, 0.8])
    u, kept, vt = trunc_svd(np.diag(s), criterion="frobenius_absolute", threshold=1.)
    assert len(kept) == rank
    assert np.linalg.norm(np.diag(s) - (u * kept) @ vt) <= 1.


def test_absolute_frobenius_error_accepts_large_threshold_and_rank_cap():
    x = np.diag([4., 3., 0.])
    assert trunc_svd(x, criterion="frobenius_absolute", threshold=3.)[1].size == 1
    assert trunc_svd(x, criterion="frobenius_absolute", threshold=0., max_rank=1)[1].size == 1
    assert trunc_svd(x, criterion="frobenius_absolute")[1].size == 3


@pytest.mark.parametrize("criterion, threshold, max_rank", [
    ("unknown", None, None), ("none", 0., None), ("relative", 1., None),
    ("cumulative", 1.1, None), ("frobenius", np.nan, None),
    ("frobenius_absolute", -1., None), ("numerical_rank", None, True),
])
def test_validate_trunc_svd_params_matches_trunc_svd(criterion, threshold, max_rank):
    params = dict(criterion=criterion, threshold=threshold, max_rank=max_rank)
    with pytest.raises(ValueError) as error:
        validate_trunc_svd_params(**params)
    with pytest.raises(ValueError) as svd_error:
        trunc_svd(np.eye(2), **params)
    assert str(error.value) == str(svd_error.value)


def test_validate_trunc_svd_params_without_matrix():
    validate_trunc_svd_params()
    validate_trunc_svd_params(criterion="frobenius", threshold=1., max_rank=np.int64(2))
    validate_trunc_svd_params(criterion="frobenius_absolute", threshold=2.)


@pytest.mark.parametrize("delta, rank", [(0., 3), (1., 2), (np.sqrt(5.), 1), (100., 1)])
def test_absolute_frobenius_keeps_smallest_rank_within_delta(delta, rank):
    _, s, _ = trunc_svd(np.diag([3., 2., 1.]), criterion="frobenius_absolute", threshold=delta)
    assert len(s) == rank


@pytest.mark.parametrize("method, parameter, expected", [
    ("none", None, [0.5, 2.0, 0.0]),
    ("absolute", 0.25, [0.5, 2.0, 0.0]),
    ("relative", 0.25, [0.5, 0.0, 0.0]),
    ("ridge", 0.5, [0.4, 0.4, 0.0]),
    ("ridge", 0.0, [0.5, 2.0, 0.0]),
])
def test_regularized_pinv_methods(method, parameter, expected):
    for s, target in [(np.array([2., 0.5, 0.]), expected), (np.zeros(2), np.zeros(2)), (np.array([]), [])]:
        result = regularized_pinv_values(s, method=method, parameter=parameter)
        np.testing.assert_allclose(result, target)


@pytest.mark.parametrize("method, parameter", [
    ("unknown", None), ("none", 0.0), ("numerical_rank", 0.1),
    ("absolute", None), ("relative", None), ("ridge", None), ("ridge", -0.1),
])
def test_regularized_pinv_rejects_invalid_method_or_parameter(method, parameter):
    with pytest.raises(ValueError):
        regularized_pinv_values(np.ones(2), method=method, parameter=parameter)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_ridge_avoids_squaring_extreme_values(scale):
    result = regularized_pinv_values(np.array([scale]), method="ridge", parameter=1.)
    np.testing.assert_allclose(result, [0.5 / scale], atol=0)
