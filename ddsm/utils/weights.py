"""Exponential column weights for snapshot matrices."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def forgetting_weights(
    n_samples: int, rho: float | None, n_init: int = 0, *, dtype: npt.DTypeLike = np.float64
) -> np.ndarray:
    """データ行列の各列に掛ける指数忘却の重みを返す。

    Parameters
    ----------
    n_samples : int
        ストリーム全体のサンプル数。
    rho : float or None
        1 ステップあたりの忘却係数。0 以上 1 以下で指定する。None の場合は等重み。
    n_init : int, default=0
        等重みで初期化した先頭のサンプル数。0 以上 ``n_samples`` 以下で指定する。
    dtype : dtype-like, default=np.float64
        重みの計算に用いる浮動小数点型。

    Returns
    -------
    weights : ndarray of shape (n_samples,)
        サンプル順に並べた列の重み。

    Notes
    -----
    先頭の ``n_init`` 列には一律に ``rho ** (n_samples - n_init)`` を掛ける。
    それ以降の列の重みは、0 始まりの列番号 i に対して
    ``rho ** (n_samples - 1 - i)`` となる。

    ``EDMD.fit`` と ``SVDEDMD.fit`` の ``sample_weight`` には戻り値の二乗を渡す。
    ``SVDOnlineEDMD`` は列の重み ``rho``、``OnlineEDMD`` は二乗誤差の重み
    ``rho**2`` を使う。
    """
    if not 0 <= n_init <= n_samples:
        raise ValueError("expected 0 <= n_init <= n_samples")
    if not np.issubdtype(np.dtype(dtype), np.floating):
        raise ValueError("dtype must be a floating-point type")
    if rho is None:
        return np.ones(n_samples, dtype=dtype)
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    weights = rho ** np.arange(n_samples - 1, -1, -1, dtype=dtype)
    if n_init > 0:
        weights[:n_init] = rho ** (n_samples - n_init)
    return weights
