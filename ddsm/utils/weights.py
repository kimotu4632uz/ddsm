"""Exponential column weights for snapshot matrices."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def forgetting_weights(
    n_samples: int, rho: float | None, n_init: int = 0, *, dtype: npt.DTypeLike = np.float64
) -> np.ndarray:
    """データ行列の各列に掛かる重みを返す(列の重みで表した忘却係数 ``rho``)。

    ``i`` 番目の列には ``rho ** (n_samples - 1 - i)`` が掛かる。初期化バッチを
    等重みで入れた場合は、その後の更新回数ぶんだけ減衰するので、先頭 ``n_init``
    列の重みは ``rho ** (n_samples - n_init)`` になる。

    EDMD.fit と SVDEDMD.fit の sample_weight には戻り値の二乗を渡す。
    SVDOnlineEDMD は列の重み rho、OnlineEDMD は二乗誤差の重み rho**2 を使う。

    Args:
        n_samples: ストリーム全体のサンプル数。
        rho: 列に掛かる忘却係数。``None`` の場合は等重み。
        n_init: 等重みで初期化したサンプル数。0 なら全列に減衰を掛ける。
        dtype: 重みの計算に使う浮動小数点型。

    Returns:
        shape ``(n_samples,)`` の重み。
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
