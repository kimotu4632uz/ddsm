"""SVD と特異値に基づく rank 打ち切りの utility を提供するモジュール。"""

from operator import index
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt
from scipy import linalg

from .validation import validate_nonnegative_tol

__all__ = [
    "SVDTruncationCriterion", "SVDInverseMethod", "trunc_svd",
    "regularized_pinv_values", "validate_trunc_svd_params", "validate_pinv_params",
]

SVDInverseMethod = Literal["none", "numerical_rank", "absolute", "relative", "ridge"]

SVDTruncationCriterion = Literal[
    "none", "relative", "absolute", "cumulative", "energy", "frobenius", "frobenius_absolute", "numerical_rank"
]


def _numerical_rank_rtol(size: int, dtype: npt.DTypeLike = np.float64) -> float:
    """丸め誤差と区別できない特異値を判定する相対閾値を返す。

    最大特異値に対する比がこの値以下の特異値は、実質 0 とみなせる。SVD の丸め誤差が
    行列の大きさとともに増えることを見込んだ値で、``numpy.linalg.matrix_rank`` の
    既定の閾値と同じ。

    Parameters
    ----------
    size : int
        SVD した行列の行数と列数の大きい方。
    dtype : DTypeLike, optional
        特異値の dtype。

    Returns
    -------
    float
        ``size`` と計算機イプシロンの積。
    """
    return float(size * np.finfo(dtype).eps)


def _validate_threshold(criterion: SVDTruncationCriterion, threshold: float | None) -> None:
    """打ち切り閾値が基準に対して有効な値かを検証する。

    Parameters
    ----------
    criterion : SVDTruncationCriterion
        打ち切り基準。
    threshold : float or None
        打ち切り閾値。

    Raises
    ------
    ValueError
        閾値を使わない基準で指定された、有限でない、または範囲外の場合。
    """
    if threshold is None:
        return
    if criterion in ("none", "numerical_rank"):
        raise ValueError(f'threshold is not used with criterion="{criterion}"')
    validate_nonnegative_tol(threshold, "threshold")
    if criterion == "relative" and threshold >= 1.0:
        raise ValueError(f'threshold must be less than 1 for criterion="relative", got {threshold}')
    if criterion in ("cumulative", "energy", "frobenius") and threshold > 1.0:
        raise ValueError(f'threshold must be at most 1 for criterion="{criterion}", got {threshold}')


def _validate_positive_integer(value: int | None, name: str) -> int | None:
    """省略可能なサイズまたはランクが正の整数か検証する。"""
    if value is None:
        return None
    message = f"{name} must be a positive integer or None, got {value}"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        size = index(value)
    except TypeError as exc:
        raise ValueError(message) from exc
    if size < 1:
        raise ValueError(message)
    return size


def validate_trunc_svd_params(
    *,
    criterion: SVDTruncationCriterion = "none",
    threshold: float | None = None,
    max_rank: int | None = None,
) -> None:
    """行列を作る前に ``trunc_svd`` の打ち切り設定を検証する。

    Parameters
    ----------
    criterion : SVDTruncationCriterion, default="none"
        特異値の打ち切り基準。
    threshold : float, optional
        基準に応じた閾値。``"none"`` と ``"numerical_rank"`` では指定しない。
    max_rank : int, optional
        保持する特異値の個数の上限。正の整数を指定する。

    Raises
    ------
    ValueError
        基準と閾値の組み合わせやランク上限が不正な場合。

    Notes
    -----
    行列の形状や特異値に依存する検証は ``trunc_svd`` で行う。
    """
    if criterion not in get_args(SVDTruncationCriterion):
        raise ValueError(f"unsupported SVD truncation criterion: {criterion}")
    _validate_threshold(criterion, threshold)
    _validate_positive_integer(max_rank, "max_rank")


def trunc_svd(
    matrix: np.ndarray,
    *,
    criterion: SVDTruncationCriterion = "none",
    threshold: float | None = None,
    max_rank: int | None = None,
    full_matrices: bool = False,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """行列の SVD を計算し、指定した基準で打ち切る。

    Parameters
    ----------
    matrix : np.ndarray
        SVD を計算する 2 次元配列。
    criterion : SVDTruncationCriterion, optional
        打ち切り基準。残す特異値は次のとおり。

        - ``"none"``: すべて。
        - ``"relative"``: 最大特異値に対する比が ``threshold`` より大きいもの。
        - ``"absolute"``: ``threshold`` より大きいもの。
        - ``"cumulative"``: 累積和の割合が ``threshold`` を超えるところまで。
        - ``"energy"``: 二乗の累積和の割合が ``threshold`` を超えるところまで。
        - ``"frobenius"``: 相対 Frobenius 誤差が ``threshold`` 以下となる最小の
          ランク（最低 1）。``max_rank`` でさらに制限すると許容誤差を超える場合がある。
        - ``"frobenius_absolute"``: 捨てる特異値の二乗和の平方根が ``threshold``
          以下となる最小ランク（最低 1）。行列全体のノルムで正規化しない。
        - ``"numerical_rank"``: 丸め誤差と区別できない実質 0 のものを除く
          すべて。最大特異値に対する比が「行数と列数の大きい方 × 計算機
          イプシロン」以下のものを除く(``numpy.linalg.matrix_rank`` の既定の
          基準と同じ)。
    threshold : float or None, optional
        打ち切り閾値。``None`` の場合は基準による打ち切りを行わない。
        指定できる範囲は、``"relative"`` では 0 以上 1 未満、``"absolute"`` と
        ``"frobenius_absolute"`` では 0 以上、``"cumulative"``、``"energy"``、
        ``"frobenius"`` では 0 以上 1 以下。閾値を
        使わない ``"none"`` と ``"numerical_rank"`` では指定できない。
    max_rank : int or None, optional
        rank の上限(1 以上)。``None`` の場合は上限なし。
    full_matrices : bool, optional
        ``scipy.linalg.svd`` に渡す ``full_matrices``。
    overwrite_a : bool, optional
        ``scipy.linalg.svd`` に渡す ``overwrite_a``。既定では入力を上書きしない。
    check_finite : bool, optional
        ``scipy.linalg.svd`` に渡す ``check_finite``。既定では非有限値を拒否する。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        打ち切り後の ``(u, s, vt)``。``vt`` は ``scipy.linalg.svd`` と同じ向き。

    Raises
    ------
    ValueError
        入力が 2 次元でない、空行列である、または基準、閾値、``max_rank`` が
        不正な場合。
        ``"relative"`` の正の閾値か ``"numerical_rank"`` で、すべての特異値が
        0 の場合。``"absolute"`` ですべての特異値が閾値以下の場合。
    """
    array = np.asarray(matrix)
    if array.ndim != 2:
        raise ValueError(f"matrix must be 2D, got shape {array.shape}")

    n_rows, n_cols = array.shape
    if n_rows == 0 or n_cols == 0:
        raise ValueError("SVD requires a non-empty matrix.")
    validate_trunc_svd_params(criterion=criterion, threshold=threshold, max_rank=max_rank)

    u, s, vt = linalg.svd(
        array,
        full_matrices=full_matrices,
        overwrite_a=overwrite_a,
        check_finite=check_finite,
    )
    rank = _truncation_rank(
        s,
        criterion=criterion,
        threshold=threshold,
        max_rank=max_rank,
        matrix_size=max(n_rows, n_cols),
    )
    return u[:, :rank], s[:rank], vt[:rank, :]


def validate_pinv_params(
    *, method: SVDInverseMethod, parameter: float | None = None
) -> float | None:
    """擬似逆の計算方法とパラメータの組み合わせを検証する。

    Parameters
    ----------
    method : SVDInverseMethod
        特異値の逆数の計算方法。
    parameter : float, optional
        打ち切り閾値または相対リッジ係数。

    Returns
    -------
    float or None
        検証した非負の値。パラメータを使わない方式では None。

    Raises
    ------
    ValueError
        未知の方式、不要な指定、値の不足、負または非有限の値の場合。
    """
    if method not in get_args(SVDInverseMethod):
        raise ValueError(f"unknown pinv method: {method!r}")
    if method in ("none", "numerical_rank"):
        if parameter is not None:
            raise ValueError(f"parameter is not used with method={method!r}")
        return None
    if parameter is None:
        raise ValueError(f"parameter is required with method={method!r}")
    return validate_nonnegative_tol(parameter, "parameter")


def regularized_pinv_values(
    singular_values: np.ndarray,
    *,
    method: SVDInverseMethod = "numerical_rank",
    parameter: float | None = None,
    matrix_size: int | None = None,
) -> np.ndarray:
    """特異値ごとに擬似逆またはリッジ正則化の係数を返す。

    Parameters
    ----------
    singular_values : np.ndarray
        特異値の 1 次元配列。
    method : SVDInverseMethod, default="numerical_rank"
        "none" は正の特異値をすべて逆数にする。"numerical_rank" は
        最大特異値 × 行列サイズ × 機械イプシロンを閾値とする。
        "absolute" は絶対閾値、"relative" は最大特異値に対する相対閾値を使う。
        "ridge" は sigma / (sigma**2 + lambda**2) を返す。
    parameter : float, optional
        "absolute" と "relative" では打ち切り閾値、"ridge" では
        lambda = parameter * 最大特異値の相対係数。その他の方式では省略する。
    matrix_size : int, optional
        行列の行数と列数の大きい方。"numerical_rank" でのみ使用し、
        省略時は特異値の個数を使う。

    Returns
    -------
    np.ndarray
        入力と同じ形の係数。ゼロ特異値と閾値以下の成分は 0。

    Raises
    ------
    ValueError
        特異値が 1 次元でない場合、方式やパラメータが不正な場合、
        または指定した行列サイズが正の整数でない場合。
    """
    values = np.asarray(singular_values)
    if values.ndim != 1:
        raise ValueError(f"singular_values must be 1D, got shape {values.shape}")
    matrix_size = _validate_positive_integer(matrix_size, "matrix_size")
    parameter = validate_pinv_params(method=method, parameter=parameter)
    inv = np.zeros(values.shape, dtype=np.result_type(values, np.float64))
    if values.size == 0:
        return inv

    tol = 0.0
    if method == "numerical_rank":
        dtype = values.dtype if np.issubdtype(values.dtype, np.inexact) else np.float64
        size = values.size if matrix_size is None else matrix_size
        tol = float(np.max(values)) * _numerical_rank_rtol(size, dtype)
    elif parameter is not None:
        tol = parameter if method == "absolute" else parameter * float(np.max(values))
        if method == "ridge":
            # 二乗によるオーバーフローを避け、ゼロ特異値は 0 のままにする。
            scale = np.hypot(values.astype(inv.dtype, copy=False), tol)
            np.divide(values, scale, out=inv, where=scale > 0)
            np.divide(inv, scale, out=inv, where=scale > 0)
            return inv

    np.divide(1.0, values, out=inv, where=values > tol)
    return inv


def _relative_truncation_rank(
    singular_values: np.ndarray,
    threshold: float,
) -> int:
    """最大特異値に対する相対閾値で残す rank を返す。

    Parameters
    ----------
    singular_values : np.ndarray
        特異値の 1 次元配列。
    threshold : float
        相対閾値。最大特異値に対する比がこれより大きい特異値を残すので、
        0 ならちょうど 0 の特異値だけを捨てる。

    Returns
    -------
    int
        残す rank。``threshold`` が 0 で特異値がすべて 0 の場合は、比を
        計算できないので 1 とする。

    Raises
    ------
    ValueError
        特異値が空、または ``threshold`` が正で特異値がすべて 0 の場合。
    """
    if singular_values.size == 0:
        raise ValueError("singular_values must be non-empty.")

    sigma0 = float(singular_values[0])
    if sigma0 == 0.0:
        if threshold == 0.0:
            return 1
        raise ValueError(
            "All singular values are zero. `threshold` truncation is not possible."
        )
    return int(np.count_nonzero((singular_values / sigma0) > threshold))


def _absolute_truncation_rank(
    singular_values: np.ndarray,
    threshold: float,
) -> int:
    """特異値そのものの値に対する閾値で残す rank を返す。

    Parameters
    ----------
    singular_values : np.ndarray
        特異値の 1 次元配列。
    threshold : float
        閾値。これより大きい特異値を残す。

    Returns
    -------
    int
        残す rank。

    Raises
    ------
    ValueError
        特異値が空、またはすべての特異値が ``threshold`` 以下の場合。
    """
    if singular_values.size == 0:
        raise ValueError("singular_values must be non-empty.")

    rank = int(np.count_nonzero(singular_values > threshold))
    if rank == 0:
        raise ValueError(
            f"All singular values are less than or equal to the threshold {threshold}."
        )
    return rank


def _numerical_rank(singular_values: np.ndarray, matrix_size: int) -> int:
    """丸め誤差と区別できない実質 0 の特異値を除いた rank を返す。

    Parameters
    ----------
    singular_values : np.ndarray
        特異値の 1 次元配列。
    matrix_size : int
        SVD した行列の行数と列数の大きい方。

    Returns
    -------
    int
        残す rank。

    Raises
    ------
    ValueError
        特異値が空、またはすべて 0 の場合。
    """
    if singular_values.size == 0:
        raise ValueError("singular_values must be non-empty.")

    threshold = singular_values[0] * _numerical_rank_rtol(matrix_size, singular_values.dtype)
    rank = int(np.count_nonzero(singular_values > threshold))
    if rank == 0:
        raise ValueError("All singular values are zero.")
    return rank


def _cumulative_truncation_rank(
    singular_values: np.ndarray,
    threshold: float,
    *,
    squared: bool = False,
) -> int:
    """累積寄与率に基づいて残す rank を返す。

    Parameters
    ----------
    singular_values : np.ndarray
        特異値の 1 次元配列。
    threshold : float
        累積寄与率の閾値。
    squared : bool, optional
        True の場合は特異値の二乗和で累積寄与率を計算する。

    Returns
    -------
    int
        残す rank。

    Raises
    ------
    ValueError
        特異値が空の場合。
    """
    if singular_values.size == 0:
        raise ValueError("singular_values must be non-empty.")

    weights = singular_values**2 if squared else singular_values
    total = weights[-1] if weights.size == 1 else np.sum(weights)
    if total == 0.0:
        return singular_values.size

    cumulative = np.cumsum(weights) / total
    indices = np.where(cumulative > threshold)[0]
    if indices.size == 0:
        return singular_values.size
    return int(indices[0] + 1)


def _frobenius_truncation_rank(
    singular_values: np.ndarray, threshold: float, *, relative: bool
) -> int:
    """相対または絶対 Frobenius 誤差を満たす最小ランクを求める。"""
    # 小さな許容誤差でも桁落ちしないよう、末尾から直接ノルムを求める。
    tails = np.hypot.accumulate(singular_values[::-1], dtype=np.result_type(singular_values, np.float64))
    delta = threshold * tails[-1] if relative else threshold
    return max(1, int(np.count_nonzero(tails > delta)))


def _truncation_rank(
    singular_values: np.ndarray,
    *,
    criterion: SVDTruncationCriterion,
    threshold: float | None,
    max_rank: int | None,
    matrix_size: int,
) -> int:
    """指定条件から最終的に残す rank を返す。

    Parameters
    ----------
    singular_values : np.ndarray
        特異値の 1 次元配列。
    criterion : SVDTruncationCriterion
        打ち切り基準。
    threshold : float or None
        打ち切り閾値。``None`` の場合は打ち切らない。
    max_rank : int or None
        rank の上限。
    matrix_size : int
        SVD した行列の行数と列数の大きい方。

    Returns
    -------
    int
        残す rank。

    Raises
    ------
    ValueError
        特異値が空、または指定した基準でランクを決定できない場合。
    """
    if singular_values.size == 0:
        raise ValueError("SVD returned no singular values.")

    if criterion == "numerical_rank":
        rank = _numerical_rank(singular_values, matrix_size)
    elif criterion == "none" or threshold is None:
        rank = singular_values.size
    elif criterion in ("frobenius", "frobenius_absolute"):
        rank = _frobenius_truncation_rank(singular_values, threshold, relative=criterion == "frobenius")
    elif criterion == "relative":
        rank = _relative_truncation_rank(singular_values, threshold)
    elif criterion == "absolute":
        rank = _absolute_truncation_rank(singular_values, threshold)
    else:
        rank = _cumulative_truncation_rank(
            singular_values, threshold, squared=(criterion == "energy")
        )

    if max_rank is not None:
        rank = min(rank, index(max_rank))
    return rank
