from __future__ import annotations

from typing import Any, Generic, Literal, Self

import numpy as np
from scipy import linalg
from sklearn.linear_model import Lasso, Ridge
from sklearn.utils.validation import check_is_fitted, validate_data
from typing_extensions import TypeVar

from ..base._dicts import BaseDict
from ..base._estimators import DDSMBaseEstimator
from ..dicts._dicts import IdentityDict

PsiXDict = TypeVar('PsiXDict', bound=BaseDict, default=IdentityDict)
PsiYDict = TypeVar('PsiYDict', bound=BaseDict, default=IdentityDict)


class _BaseEDMD(DDSMBaseEstimator, Generic[PsiXDict, PsiYDict]):
    """Shared lifting dictionaries, prediction and operator conventions."""
    psix_: PsiXDict
    psiy_: PsiYDict
    K_: np.ndarray
    _psix_cls: type[PsiXDict]
    _psix_kwargs: dict[str, Any] | None
    _psiy_cls: type[PsiYDict]
    _psiy_kwargs: dict[str, Any] | None
    _is_psix_fitted: bool
    _is_psiy_fitted: bool
    _y_ndim_1d: bool

    def __init__(
        self,
        psix_cls: type[PsiXDict] = IdentityDict,
        psix_kwargs: dict[str, Any] | None = None,
        psiy_cls: type[PsiYDict] = IdentityDict,
        psiy_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.psix_cls = psix_cls
        self.psix_kwargs = psix_kwargs
        self.psiy_cls = psiy_cls
        self.psiy_kwargs = psiy_kwargs

    def _lift_batch(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Validate loss weights and fit dictionaries on the unweighted snapshots."""
        X, y = validate_data(self, X, y, reset=True, multi_output=True)
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if sample_weight.shape != (len(X),):
                raise ValueError("sample_weight must have shape (n_samples,)")
            if (not np.isfinite(sample_weight).all() or np.any(sample_weight < 0)
                    or not np.any(sample_weight > 0)):
                raise ValueError("sample_weight must be finite, nonnegative and not all zero")
        self._y_ndim_1d = y.ndim == 1
        if self._y_ndim_1d:
            y = y[:, None]
        self._fit_psix(X)
        self._fit_psiy(y)
        return self.psix_.lift(X), self.psiy_.lift(y), sample_weight

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the next state using the fitted EDMD model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            State at current time steps.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Predicted state at next time steps.
        """
        check_is_fitted(self, 'K_')
        X = validate_data(self, X, reset=False)
        PsiX = self.psix_.lift(X)
        Psiy = PsiX @ self.K_
        y = self.psiy_.reconstruct(Psiy)
        if hasattr(self, '_y_ndim_1d') and self._y_ndim_1d:
            y = y.ravel()
        return y

    def _fit_psix(self, X: np.ndarray) -> None:
        """
        Initialize and fit the input lifting dictionary (PsiX).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data used to determine the input dictionary's parameters.
        """
        if not hasattr(self, 'psix_') or not self._is_psix_fitted:
            self.psix_ = self.psix_cls(**self.psix_kwargs.copy() if self.psix_kwargs is not None else {})
            self.psix_.fit(X)
            self._is_psix_fitted = True

    def _fit_psiy(self, y: np.ndarray) -> None:
        """
        Initialize and fit the output lifting dictionary (PsiY).

        Parameters
        ----------
        y : ndarray of shape (n_samples, n_targets)
            Training data used to determine the output dictionary's parameters.
        """
        if not hasattr(self, 'psiy_') or not self._is_psiy_fitted:
            self.psiy_ = self.psiy_cls(**self.psiy_kwargs.copy() if self.psiy_kwargs is not None else {})
            self.psiy_.fit(y)
            self._is_psiy_fitted = True

    @property
    def right_K(self) -> np.ndarray:
        """
        The Koopman operator acting on the right, i.e., `PsiY = PsiX @ K`.
        """
        check_is_fitted(self, 'K_')
        return self.K_

    @property
    def left_K(self) -> np.ndarray:
        """
        The Koopman operator acting on the left (adjoint), i.e., `PsiY = K @ PsiX`.
        """
        return self.K_.conj().T

    def right_L(self, dt: float) -> np.ndarray:
        """
        The continuous-time generator operator (right), i.e., `dPsi = Psi @ L`.

        Parameters
        ----------
        dt : float
            Time step size.

        Returns
        -------
        ndarray
            Matrix logarithm of K divided by dt.
        """
        return linalg.logm(self.K_) / dt

    def left_L(self, dt: float) -> np.ndarray:
        """
        The continuous-time generator operator (left/adjoint), i.e., `dPsi = L @ Psi`.

        Parameters
        ----------
        dt : float
            Time step size.

        Returns
        -------
        ndarray
            Adjoint of the right generator.
        """
        return self.right_L(dt).conj().T

    @property
    def psix_cls(self) -> type[PsiXDict]:
        """
        Class type for the input lifting dictionary.

        Setting this resets the `is_psix_fitted` flag.
        """
        return self._psix_cls

    @psix_cls.setter
    def psix_cls(self, value: type[PsiXDict]) -> None:
        self._psix_cls = value
        self._is_psix_fitted = False

    @property
    def psix_kwargs(self) -> dict[str, Any] | None:
        """
        Keyword arguments for the input lifting dictionary initialization.

        Setting this resets the `is_psix_fitted` flag.
        """
        return self._psix_kwargs

    @psix_kwargs.setter
    def psix_kwargs(self, value: dict[str, Any] | None) -> None:
        self._psix_kwargs = value
        self._is_psix_fitted = False

    @property
    def psiy_cls(self) -> type[PsiYDict]:
        """
        Class type for the output lifting dictionary.

        Setting this resets the `is_psiy_fitted` flag.
        """
        return self._psiy_cls

    @psiy_cls.setter
    def psiy_cls(self, value: type[PsiYDict]) -> None:
        self._psiy_cls = value
        self._is_psiy_fitted = False

    @property
    def psiy_kwargs(self) -> dict[str, Any] | None:
        """
        Keyword arguments for the output lifting dictionary initialization.

        Setting this resets the `is_psiy_fitted` flag.
        """
        return self._psiy_kwargs

    @psiy_kwargs.setter
    def psiy_kwargs(self, value: dict[str, Any] | None) -> None:
        self._psiy_kwargs = value
        self._is_psiy_fitted = False

    @property
    def is_psix_fitted(self) -> bool:
        """
        Status indicating whether the input lifting dictionary has been fitted.
        """
        return self._is_psix_fitted

    @is_psix_fitted.setter
    def is_psix_fitted(self, value: bool) -> None:
        self._is_psix_fitted = value

    @property
    def is_psiy_fitted(self) -> bool:
        """
        Status indicating whether the output lifting dictionary has been fitted.
        """
        return self._is_psiy_fitted

    @is_psiy_fitted.setter
    def is_psiy_fitted(self, value: bool) -> None:
        self._is_psiy_fitted = value


def _apply_sample_weight(
    X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale lifted rows by the square root of each loss weight."""
    if sample_weight is None:
        return X, y
    scale = np.sqrt(sample_weight)[:, None]
    return X * scale, y * scale


class EDMD(_BaseEDMD[PsiXDict, PsiYDict]):
    """
    Extended Dynamic Mode Decomposition (EDMD) estimator.

    Parameters
    ----------
    psix_cls : type[BaseDict], default=IdentityDict
        Class type for the input lifting dictionary.
    psix_kwargs : dict, optional
        Arguments for initializing `psix_cls`.
    psiy_cls : type[BaseDict], default=IdentityDict
        Class type for the output lifting dictionary.
    psiy_kwargs : dict, optional
        Arguments for initializing `psiy_cls`.
    reg : {'none', 'lasso', 'ridge'}, default='none'
        Regularization type for computing the Koopman operator.
    reg_kwargs : dict, optional
        Arguments passed to the underlying Scikit-learn regressor.

    Attributes
    ----------
    psix_ : BaseDict
        Fitted input lifting dictionary instance.
    psiy_ : BaseDict
        Fitted output lifting dictionary instance.
    K_ : ndarray
        The computed Koopman operator (matrix).
    """
    _reg: Literal['none', 'lasso', 'ridge']
    _reg_kwargs: dict[str, Any] | None

    def __init__(
        self,
        psix_cls: type[PsiXDict] = IdentityDict,
        psix_kwargs: dict[str, Any] | None = None,
        psiy_cls: type[PsiYDict] = IdentityDict,
        psiy_kwargs: dict[str, Any] | None = None,
        reg: Literal['none', 'lasso', 'ridge'] = 'none',
        reg_kwargs: dict[str, Any] | None = None
    ) -> None:
        """Initialize the EDMD estimator."""
        super().__init__(psix_cls, psix_kwargs, psiy_cls, psiy_kwargs)
        self.reg = reg
        self.reg_kwargs = reg_kwargs

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        """
        Fit the EDMD model by estimating the Koopman operator K.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            State at current time steps.
        y : ndarray of shape (n_samples, n_features)
            State at next time steps.

        sample_weight : ndarray of shape (n_samples,), optional
            Nonnegative loss weights, applied after fitting the dictionaries.

        Returns
        -------
        EDMD
            The fitted instance.
        """
        PsiX, Psiy, sample_weight = self._lift_batch(X, y, sample_weight)
        if self.reg == 'none':
            PsiX, Psiy = _apply_sample_weight(PsiX, Psiy, sample_weight)
            G = PsiX.T @ PsiX
            A = PsiX.T @ Psiy
            self.K_ = linalg.pinv(G) @ A
        elif self.reg == 'lasso' or self.reg == 'ridge':
            reg_kwargs = self.reg_kwargs.copy() if self.reg_kwargs is not None else {}
            reg_kwargs.setdefault('fit_intercept', False)
            reg = Lasso(**reg_kwargs) if self.reg == 'lasso' else Ridge(**reg_kwargs)
            reg.fit(PsiX, Psiy, sample_weight=sample_weight)
            self.K_ = np.atleast_2d(reg.coef_).T

        else:
            raise ValueError(f'Invalid regularization type: {self.reg}. Must be one of "none", "lasso", or "ridge".')
        return self

    @property
    def reg(self) -> Literal['none', 'lasso', 'ridge']:
        """
        The type of regularization to use during fitting.

        Options are 'none', 'lasso', or 'ridge'.
        """
        return self._reg

    @reg.setter
    def reg(self, value: Literal['none', 'lasso', 'ridge']) -> None:
        self._reg = value

    @property
    def reg_kwargs(self) -> dict[str, Any] | None:
        """
        Keyword arguments for the regularization (Scikit-learn estimator).
        """
        return self._reg_kwargs

    @reg_kwargs.setter
    def reg_kwargs(self, value: dict[str, Any] | None) -> None:
        self._reg_kwargs = value
