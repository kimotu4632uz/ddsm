import math

import pytest

from ddsm.utils.validation import validate_nonnegative_tol


def test_validate_nonnegative_tol_preserves_none():
    assert validate_nonnegative_tol(None, "tol") is None


@pytest.mark.parametrize("value", [0, 1e-10, 2])
def test_validate_nonnegative_tol_returns_float(value):
    result = validate_nonnegative_tol(value, "tol")
    assert isinstance(result, float)
    assert result == value


@pytest.mark.parametrize("value", [-1, math.nan, math.inf, -math.inf])
def test_validate_nonnegative_tol_reports_argument_name(value):
    with pytest.raises(ValueError, match="residual_tol must be non-negative and finite"):
        validate_nonnegative_tol(value, "residual_tol")
