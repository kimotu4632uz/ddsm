from __future__ import annotations

from typing import Any, Self

import numpy as np

from ..dicts._dicts import IdentityDict
from ..utils.svd import SVDTruncationCriterion, trunc_svd, truncated_pinv_values
from ._edmd import PsiXDict, PsiYDict, _BaseEDMD, _apply_sample_weight


class SVDEDMD(_BaseEDMD[PsiXDict, PsiYDict]):
    """Batch EDMD using separate SVDs of the weighted snapshot matrices.

    The input and output dictionary arguments follow EDMD. Both decompositions
    use the same criterion and threshold as ddsm.utils.svd.trunc_svd.
    The default "none" keeps all components. Use "frobenius" for a relative
    error bound or "relative" for a cutoff relative to the largest singular value.

    pinv_rtol discards input singular values at or below pinv_rtol * s_max.
    None uses numerical rank and zero retains all positive singular values.
    For Ridge regression, use EDMD(reg="ridge").
    """

    def __init__(
        self,
        psix_cls: type[PsiXDict] = IdentityDict,
        psix_kwargs: dict[str, Any] | None = None,
        psiy_cls: type[PsiYDict] = IdentityDict,
        psiy_kwargs: dict[str, Any] | None = None,
        criterion: SVDTruncationCriterion = "none",
        threshold: float | None = None,
        pinv_rtol: float | None = None,
    ) -> None:
        super().__init__(psix_cls, psix_kwargs, psiy_cls, psiy_kwargs)
        self.criterion = criterion
        self.threshold = threshold
        self.pinv_rtol = pinv_rtol

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        """Fit snapshot pairs with optional nonnegative loss weights of shape (n_samples,)."""
        if self.pinv_rtol is not None and (not np.isfinite(self.pinv_rtol) or self.pinv_rtol < 0):
            raise ValueError("pinv_rtol must be finite and non-negative")

        x_lift, y_lift, weights = self._lift_batch(X, y, sample_weight)
        xw, yw = _apply_sample_weight(x_lift, y_lift, weights)
        ux, sx, vxh = trunc_svd(
            xw.T, criterion=self.criterion, threshold=self.threshold, overwrite_a=False
        )
        uy, sy, vyh = trunc_svd(
            yw.T, criterion=self.criterion, threshold=self.threshold, overwrite_a=False
        )
        scale = float(sx[0]) if sx.size else 0.0
        inverse = truncated_pinv_values(
            sx,
            pinv_tol=None if self.pinv_rtol is None else self.pinv_rtol * scale,
            matrix_size=max(xw.shape),
        )
        left = (uy * sy) @ (vyh @ vxh.conj().T) @ (inverse[:, None] * ux.conj().T)
        self.K_ = left.conj().T
        return self
