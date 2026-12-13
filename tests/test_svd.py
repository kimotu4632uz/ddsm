import numpy as np
import pytest

from ddsm.utils.svd import trunc_svd


def test_trunc_svd_zero_threshold_discards_only_exact_zeros() -> None:
    matrix = np.diag([3.0, 1.0e-14, 0.0])

    assert trunc_svd(matrix, criterion="relative", threshold=0.0, overwrite_a=False)[1].size == 2
    assert trunc_svd(matrix, criterion="relative", threshold=None, overwrite_a=False)[1].size == 3


def test_trunc_svd_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError, match="threshold"):
        trunc_svd(np.eye(2), criterion="relative", threshold=-1.0)


def test_trunc_svd_relative_criterion_keeps_rank_one_for_zero_matrix() -> None:
    assert trunc_svd(np.zeros((3, 4)), criterion="relative", threshold=0.0)[1].size == 1
    with pytest.raises(ValueError, match="close to zero"):
        trunc_svd(np.zeros((3, 4)), criterion="relative", threshold=1.0e-8)
