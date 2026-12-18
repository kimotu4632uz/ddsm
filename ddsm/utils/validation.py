"""許容値の検証に使う共通関数。"""

import math

__all__ = ["validate_nonnegative_tol"]


def validate_nonnegative_tol(value: float | None, name: str) -> float | None:
    """省略可能な許容値を有限かつ非負の float に変換する。

    Parameters
    ----------
    value : float or None
        検証する許容値。
    name : str
        エラーメッセージに表示する引数名。

    Returns
    -------
    float or None
        変換した許容値。入力が None の場合は None。

    Raises
    ------
    ValueError
        許容値が負または非有限の場合。
    """
    if value is None:
        return None
    tol = float(value)
    if not math.isfinite(tol) or tol < 0:
        raise ValueError(f"{name} must be non-negative and finite, got {value}")
    return tol
