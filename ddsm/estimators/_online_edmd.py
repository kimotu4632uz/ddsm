from __future__ import annotations

import abc
from typing import Any, Literal, Self

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import validate_data

from ..dicts._dicts import IdentityDict
from ..utils.svd import SVDTruncationCriterion, regularized_pinv_values, trunc_svd
from ._edmd import _BaseEDMD, PsiXDict, PsiYDict


class _BaseOnlineEDMD(_BaseEDMD[PsiXDict, PsiYDict]):
    """
    Common interface of the online EDMD estimators.

    The dictionaries, `predict` and the operator properties are inherited from
    `_BaseEDMD`. Subclasses implement how the lifted data initialize and update the
    operator `K_`.
    """
    rho: float
    n_samples_seen_: int

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """
        Initialize the model with the first snapshot pairs.

        Any previously learned state is discarded. Use `partial_fit` to update
        the model with further data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            State at current time steps.
        y : ndarray of shape (n_samples, n_features)
            State at next time steps.

        Returns
        -------
        Self
            The fitted instance.
        """
        self._check_params()
        PsiX, Psiy = self._validate_and_lift(X, y, reset=True)
        self._initialize(PsiX, Psiy)
        return self

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """
        Update the model with new snapshot pairs, one pair at a time.

        If the model has not been fitted yet, this is equivalent to `fit`.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            State at current time steps, ordered from the oldest to the newest.
        y : ndarray of shape (n_samples, n_features)
            State at next time steps.

        Returns
        -------
        Self
            The updated instance.
        """
        if not hasattr(self, 'K_'):
            return self.fit(X, y)
        self._check_params()
        PsiX, Psiy = self._validate_and_lift(X, y, reset=False)
        for psi_x, psi_y in zip(PsiX, Psiy, strict=True):
            self._update_lifted(psi_x, psi_y)
        return self

    def update_unchecked(self, x: np.ndarray, y: np.ndarray) -> None:
        """
        Update the model with a single snapshot pair without input validation.

        The result is the same as `partial_fit` with one sample. Validating the
        input takes a considerable part of the time of one update, so use this
        method when pairs arrive one by one or when measuring the update time.

        Parameters
        ----------
        x : ndarray of shape (n_features,)
            State at the current time step.
        y : ndarray of shape (n_features,)
            State at the next time step.

        Raises
        ------
        NotFittedError
            If the model has not been fitted yet.
        """
        if not hasattr(self, 'K_'):
            raise NotFittedError(f'{type(self).__name__} must be fitted before calling update_unchecked.')
        self._update_lifted(self.psix_.lift_point_unchecked(x), self.psiy_.lift_point_unchecked(y))

    def _validate_and_lift(self, X: np.ndarray, y: np.ndarray, reset: bool) -> tuple[np.ndarray, np.ndarray]:
        """
        Validate snapshot pairs and map them to the lifted spaces.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            State at current time steps.
        y : ndarray of shape (n_samples, n_features) or (n_samples,)
            State at next time steps.
        reset : bool
            Whether the shapes of the data are newly registered (`fit`) or
            compared with the registered ones (`partial_fit`).

        Returns
        -------
        tuple[ndarray, ndarray]
            Lifted data of shape (n_samples, n_psix) and (n_samples, n_psiy).
        """
        X, y = validate_data(
            self, X, y, reset=reset, multi_output=True, y_numeric=True, dtype=np.float64
        )
        y_ndim_1d = (y.ndim == 1)
        if y_ndim_1d:
            y = y[:, np.newaxis]
        if reset:
            self._y_ndim_1d = y_ndim_1d
            self._fit_psix(X)
            self._fit_psiy(y)
        elif y_ndim_1d != self._y_ndim_1d or y.shape[1] != self.psiy_.dim_:
            raise ValueError(
                f'y has {y.shape[1]} targets (1D: {y_ndim_1d}), but {type(self).__name__} '
                f'was fitted with {self.psiy_.dim_} targets (1D: {self._y_ndim_1d}).'
            )
        return self.psix_.lift(X), self.psiy_.lift(y)

    def _check_params(self) -> None:
        """Check the hyperparameters."""
        if not 0.0 < self.rho <= 1.0:
            raise ValueError(f'rho must satisfy 0 < rho <= 1, got {self.rho}')

    @abc.abstractmethod
    def _initialize(self, PsiX: np.ndarray, Psiy: np.ndarray) -> None:
        """
        Initialize the operator with lifted data.

        Parameters
        ----------
        PsiX : ndarray of shape (n_samples, n_psix)
            Lifted current states.
        Psiy : ndarray of shape (n_samples, n_psiy)
            Lifted next states.
        """
        ...

    @abc.abstractmethod
    def _update_lifted(self, psi_x: np.ndarray, psi_y: np.ndarray) -> None:
        """
        Update the operator with one lifted snapshot pair.

        Parameters
        ----------
        psi_x : ndarray of shape (n_psix,)
            Lifted current state.
        psi_y : ndarray of shape (n_psiy,)
            Lifted next state.
        """
        ...


class OnlineEDMD(_BaseOnlineEDMD[PsiXDict, PsiYDict]):
    """
    Online EDMD estimator based on recursive least squares (RLS).

    This is the weighted online DMD of Zhang et al. (2019) applied to lifted
    data. It minimizes the exponentially weighted cost
    `sum_i rho^(k-i) ||psi_y(y_i) - K^T psi_x(x_i)||^2` by updating the operator
    and the scaled inverse Gram matrix with the Sherman-Morrison formula. One
    update costs `O(n_psix^2 + n_psix n_psiy)`.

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
    rho : float, default=1.0
        Forgetting factor of the cost function, `0 < rho <= 1`. Each column of
        the data matrix is weighted by `sqrt(rho)` per step, so the value
        corresponding to `SVDOnlineEDMD(rho=r)` is `rho=r**2`.
    init : {'identity', 'batch'}, default='identity'
        How `fit` initializes the model. `'identity'` starts from `K = 0` and
        `P = alpha * I` and processes the samples one by one with forgetting.
        `'batch'` solves the ordinary least squares problem with equal weights,
        which requires lifted data of full rank.
    alpha : float, default=1e4
        Scale of the initial inverse Gram matrix for `init='identity'`. The
        result approaches the exact weighted least squares solution as `alpha`
        increases.
    symmetrize : bool, default=False
        Whether to symmetrize `P_hat_` after every update.

    Attributes
    ----------
    psix_ : BaseDict
        Fitted input lifting dictionary instance.
    psiy_ : BaseDict
        Fitted output lifting dictionary instance.
    K_ : ndarray of shape (n_psix, n_psiy)
        The current Koopman operator (matrix).
    P_hat_ : ndarray of shape (n_psix, n_psix)
        Inverse of the weighted Gram matrix, scaled by `1 / rho`.
    n_samples_seen_ : int
        Number of snapshot pairs processed so far.

    Notes
    -----
    The update formula of the paper relies on the symmetry of `P_hat_`. With
    `rho < 1`, the asymmetric part caused by rounding errors is multiplied by
    `1 / rho` at every update and grows exponentially. `symmetrize=True`, which
    is not part of the original algorithm, prevents this growth.

    References
    ----------
    H. Zhang, C. W. Rowley, E. A. Deem, and L. N. Cattafesta, "Online dynamic
    mode decomposition for time-varying systems", SIAM J. Appl. Dyn. Syst. 18
    (2019).
    """
    P_hat_: np.ndarray

    def __init__(
        self,
        psix_cls: type[PsiXDict] = IdentityDict,
        psix_kwargs: dict[str, Any] | None = None,
        psiy_cls: type[PsiYDict] = IdentityDict,
        psiy_kwargs: dict[str, Any] | None = None,
        rho: float = 1.0,
        init: Literal['identity', 'batch'] = 'identity',
        alpha: float = 1.0e4,
        symmetrize: bool = False,
    ) -> None:
        """Initialize the OnlineEDMD estimator."""
        super().__init__(
            psix_cls=psix_cls,
            psix_kwargs=psix_kwargs,
            psiy_cls=psiy_cls,
            psiy_kwargs=psiy_kwargs,
        )
        self.rho = rho
        self.init = init
        self.alpha = alpha
        self.symmetrize = symmetrize

    def _check_params(self) -> None:
        """Check the hyperparameters."""
        super()._check_params()
        if self.init not in ('identity', 'batch'):
            raise ValueError(f'Invalid init: {self.init}. Must be "identity" or "batch".')
        if not np.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError(f'alpha must be finite and positive, got {self.alpha}')

    def _initialize(self, PsiX: np.ndarray, Psiy: np.ndarray) -> None:
        """Initialize `K_` and `P_hat_` (Section 2.2 of the paper)."""
        n_psix = PsiX.shape[1]
        if self.init == 'identity':
            self.K_ = np.zeros((n_psix, Psiy.shape[1]))
            self.P_hat_ = self.alpha * np.eye(n_psix)
            self.n_samples_seen_ = 0
            for psi_x, psi_y in zip(PsiX, Psiy, strict=True):
                self._update_lifted(psi_x, psi_y)
            return

        rank = np.linalg.matrix_rank(PsiX)
        if rank < n_psix:
            raise np.linalg.LinAlgError(
                f'init="batch" requires lifted data of rank {n_psix}, got rank {rank}. '
                'Use more samples or init="identity".'
            )
        P = np.linalg.inv(PsiX.T @ PsiX)
        self.K_ = P @ (PsiX.T @ Psiy)
        self.P_hat_ = P / self.rho
        self.n_samples_seen_ = PsiX.shape[0]

    def _update_lifted(self, psi_x: np.ndarray, psi_y: np.ndarray) -> None:
        """Update `K_` and `P_hat_` (Eqs. (15) and (16) of the paper)."""
        p_x = self.P_hat_ @ psi_x
        gamma = 1.0 / (1.0 + psi_x @ p_x)
        self.K_ += gamma * np.outer(p_x, psi_y - psi_x @ self.K_)
        self.P_hat_ = (self.P_hat_ - gamma * np.outer(p_x, p_x)) / self.rho
        if self.symmetrize:
            self.P_hat_ = 0.5 * (self.P_hat_ + self.P_hat_.T)
        self.n_samples_seen_ += 1


class SVDOnlineEDMD(_BaseOnlineEDMD[PsiXDict, PsiYDict]):
    """
    Online EDMD estimator based on the incremental SVD.

    This is the weighted incremental DMD of Alfatlawi and Srivastava (2020)
    applied to lifted data. It updates the SVD of the weighted data matrix and
    the operator for every new snapshot pair. One update costs
    `O(n_psix n_psiy + n_psix r^2 + r^3)` for the rank `r`.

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
    rho : float, default=1.0
        Forgetting factor applied to each column of the data matrix per step,
        `0 < rho <= 1`. The corresponding value for `OnlineEDMD` is `rho**2`.
    criterion : SVDTruncationCriterion, default='numerical_rank'
        How the singular values to keep are determined, passed to
        `ddsm.utils.svd.trunc_svd`. `'numerical_rank'` discards only those that
        are zero up to rounding errors. The experiments of the paper use
        `'absolute'`.
    threshold : float, optional
        Threshold passed to `trunc_svd`. Not accepted for `'none'` and
        `'numerical_rank'`. For the other criteria, `None` keeps all singular
        values in the same way as `'none'`.

    Attributes
    ----------
    psix_ : BaseDict
        Fitted input lifting dictionary instance.
    psiy_ : BaseDict
        Fitted output lifting dictionary instance.
    K_ : ndarray of shape (n_psix, n_psiy)
        The current Koopman operator (matrix).
    U_ : ndarray of shape (n_psix, r)
        Left singular vectors of the weighted data matrix whose columns are the
        lifted states.
    singular_values_ : ndarray of shape (r,)
        Singular values of the weighted data matrix.
    n_samples_seen_ : int
        Number of snapshot pairs processed so far.

    Notes
    -----
    New data are projected onto the span of `U_`, so the rank never exceeds the
    rank of the data passed to `fit`. The result equals the weighted least
    squares solution only if these data span the whole lifted space. Pass at
    least `n_psix` samples to `fit`.

    The singular values are truncated at `fit` and at every update. For the same
    reason as above, discarded directions are not recovered by later updates.
    With `'cumulative'` and `'energy'`, every update may discard up to the given
    fraction, so the error accumulates over the updates. Without truncation
    (`'none'` or `threshold=None`), singular values close to zero are kept, and
    the operator may diverge if the lifted data are rank deficient.
    Exact zeros contribute zero to the pseudoinverse, even without truncation.

    References
    ----------
    M. Alfatlawi and V. Srivastava, "An incremental approach to online dynamic
    mode decomposition for time-varying systems with applications to EEG data
    modeling", arXiv:1908.01047 (2020).
    """
    U_: np.ndarray
    singular_values_: np.ndarray

    def __init__(
        self,
        psix_cls: type[PsiXDict] = IdentityDict,
        psix_kwargs: dict[str, Any] | None = None,
        psiy_cls: type[PsiYDict] = IdentityDict,
        psiy_kwargs: dict[str, Any] | None = None,
        rho: float = 1.0,
        criterion: SVDTruncationCriterion = 'numerical_rank',
        threshold: float | None = None,
    ) -> None:
        """Initialize the SVDOnlineEDMD estimator."""
        super().__init__(
            psix_cls=psix_cls,
            psix_kwargs=psix_kwargs,
            psiy_cls=psiy_cls,
            psiy_kwargs=psiy_kwargs,
        )
        self.rho = rho
        self.criterion = criterion
        self.threshold = threshold

    def _initialize(self, PsiX: np.ndarray, Psiy: np.ndarray) -> None:
        """Initialize `K_` and the SVD with the standard DMD (Eq. (16) of the paper)."""
        self.U_, self.singular_values_, vt = trunc_svd(
            PsiX.T, criterion=self.criterion, threshold=self.threshold, overwrite_a=False
        )
        s_inv = regularized_pinv_values(self.singular_values_, method="none")
        self.K_ = (self.U_ * s_inv) @ (vt @ Psiy)
        self.n_samples_seen_ = PsiX.shape[0]

    def _update_lifted(self, psi_x: np.ndarray, psi_y: np.ndarray) -> None:
        """Update the SVD (Proposition 1) and `K_` (Theorem 1, Eq. (33))."""
        # The paper decomposes [Sigma, U^T x / rho] and multiplies the singular
        # values by rho. Scaling the matrix instead gives the same factors, and
        # the threshold then applies to the singular values of the data matrix.
        S = np.hstack([
            np.diag(self.rho * self.singular_values_),
            (self.U_.T @ psi_x)[:, np.newaxis],
        ])
        u_s, self.singular_values_, vt_s = trunc_svd(
            S, criterion=self.criterion, threshold=self.threshold
        )
        self.U_ = self.U_ @ u_s

        # Last row of V_s, i.e. the components of the new column.
        v_new = vt_s[:, -1]
        s_inv = regularized_pinv_values(self.singular_values_, method="none")
        gain = self.U_ @ (v_new * s_inv)
        self.K_ += np.outer(gain, psi_y - psi_x @ self.K_)
        self.n_samples_seen_ += 1
