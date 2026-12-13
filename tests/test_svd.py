import numpy as np
import pytest

from ddsm.utils.svd import trunc_svd, truncated_pinv_values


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


@pytest.mark.parametrize("criterion", ["none", "numerical_rank"])
def test_trunc_svd_rejects_unused_threshold(criterion: str) -> None:
    with pytest.raises(ValueError, match="threshold is not used"):
        trunc_svd(np.eye(3), criterion=criterion, threshold=0.1)


def test_trunc_svd_relative_criterion_keeps_rank_one_for_zero_matrix() -> None:
    assert trunc_svd(np.zeros((3, 4)), criterion="relative", threshold=0.0)[1].size == 1
    with pytest.raises(ValueError, match="close to zero"):
        trunc_svd(np.zeros((3, 4)), criterion="relative", threshold=1.0e-8)


def test_trunc_svd_absolute_criterion_depends_on_scale() -> None:
    matrix = matrix_with_singular_values([10.0, 2.0, 0.6])

    def rank(scale: float, criterion: str) -> int:
        return trunc_svd(scale * matrix, criterion=criterion, threshold=0.1)[1].size

    assert (rank(1.0, "relative"), rank(0.1, "relative")) == (2, 2)
    assert (rank(1.0, "absolute"), rank(0.1, "absolute")) == (3, 2)


@pytest.mark.parametrize(
    ("criterion", "threshold"),
    [("relative", -1.0), ("absolute", -1.0), ("absolute", 10.1)],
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


def test_truncated_pinv_values_ignores_rounding_noise_by_default() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(30, 5)) @ rng.normal(size=(5, 20))
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)

    inv = truncated_pinv_values(s, pinv_tol=None, matrix_size=max(matrix.shape))

    assert np.count_nonzero(inv) == 5
    assert np.allclose((vt.T * inv) @ u.T, np.linalg.pinv(matrix))


def test_truncated_pinv_values_uses_matrix_size_for_default_threshold() -> None:
    s = np.array([1.0, 1.0e-14])

    assert np.count_nonzero(truncated_pinv_values(s, None)) == 2
    assert np.count_nonzero(truncated_pinv_values(s, None, matrix_size=1000)) == 1


def test_truncated_pinv_values_respects_explicit_threshold() -> None:
    s = np.array([2.0, 1.0e-20, 0.0])

    assert np.allclose(truncated_pinv_values(s, 0.0)[:2], [0.5, 1.0e20])
    assert np.allclose(truncated_pinv_values(s, 1.0e-3), [0.5, 0.0, 0.0])


@pytest.mark.parametrize("values", [[], [0.0, 0.0]])
def test_truncated_pinv_values_handles_no_nonzero_values(values: list[float]) -> None:
    assert np.array_equal(truncated_pinv_values(np.array(values), None), np.zeros(len(values)))
