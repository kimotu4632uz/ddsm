from __future__ import annotations

from typing import Any, Self

import numpy as np

from ..dicts._dicts import IdentityDict
from ..utils.svd import SVDTruncationCriterion, trunc_svd, truncated_pinv_values
from ._edmd import PsiXDict, PsiYDict, _BaseEDMD, _apply_sample_weight


class SVDEDMD(_BaseEDMD[PsiXDict, PsiYDict]):
    """Batch EDMD using separate SVDs of the weighted snapshot matrices.

    Parameters
    ----------
    psix_cls : type[BaseDict], default=IdentityDict
        Dictionary class for the input states.
    psix_kwargs : dict, optional
        Keyword arguments passed to ``psix_cls``.
    psiy_cls : type[BaseDict], default=IdentityDict
        Dictionary class for the output states.
    psiy_kwargs : dict, optional
        Keyword arguments passed to ``psiy_cls``.
    criterion : SVDTruncationCriterion, default="none"
        Truncation criterion passed to ``trunc_svd`` for both matrices.
        Use ``"frobenius"`` for a relative Frobenius error bound or
        ``"relative"`` for a cutoff relative to the largest singular value.
    threshold : float, optional
        Threshold for the selected criterion. Omit for ``"none"`` and
        ``"numerical_rank"``.
    pinv_rtol : float, optional
        Discard input singular values at or below ``pinv_rtol * s_max``
        when computing the pseudoinverse. None uses the numerical rank
        tolerance. Zero keeps all positive singular values.

    Attributes
    ----------
    K_ : ndarray of shape (n_psix, n_psiy)
        Estimated Koopman operator in the lifted coordinates.

    Notes
    -----
    For ridge regression, use ``EDMD(reg="ridge")``.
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
        """Estimate the Koopman operator from snapshot pairs.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input states.
        y : ndarray of shape (n_samples, n_outputs)
            Corresponding output states.
        sample_weight : ndarray of shape (n_samples,), optional
            Nonnegative loss weights. The square root of each weight scales
            both lifted snapshots after fitting the dictionaries.

        Returns
        -------
        SVDEDMD
            The fitted instance.
        """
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
