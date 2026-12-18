"""列の追加・置換によって実行列の thin SVD を逐次更新する。"""

from __future__ import annotations

import operator
from copy import deepcopy
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from scipy.linalg import norm, qr

from .svd import (
    SVDTruncationCriterion,
    _numerical_rank_rtol,
    _validate_positive_integer,
    trunc_svd,
    validate_trunc_svd_params,
)
from .validation import validate_nonnegative_tol
from .weights import forgetting_weights

__all__ = ["OnlineSVD", "WindowedSVD"]


class _BaseOnlineSVD:
    """逐次 SVD の因子を管理し、変換と残差の射影を行う。

    Parameters
    ----------
    criterion : SVDTruncationCriterion, default="none"
        初期行列と更新時の小行列に適用する ``trunc_svd`` の打ち切り基準。
    threshold : float, optional
        打ち切りの閾値。``"none"`` と ``"numerical_rank"`` では指定しない。
    max_rank : int, optional
        保持する特異値の個数の上限。
    expand_basis : bool, default=True
        新しい列の残差方向を左特異空間に追加するかどうか。
        False の場合は既存の左特異空間内で更新する。
    residual_tol : float, optional
        基底に追加する残差の相対閾値。省略時は行列サイズと
        計算精度から決める。
    dtype : dtype-like, default=np.float64
        計算に用いる浮動小数点型。np.float32 または np.float64。
    """

    def __init__(
        self,
        *,
        criterion: SVDTruncationCriterion = "none",
        threshold: float | None = None,
        max_rank: int | None = None,
        expand_basis: bool = True,
        residual_tol: float | None = None,
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        validate_trunc_svd_params(criterion=criterion, threshold=threshold, max_rank=max_rank)
        self.criterion = criterion
        self.threshold = threshold
        self.max_rank = max_rank
        if not isinstance(expand_basis, (bool, np.bool_)):
            raise TypeError("expand_basis must be boolean")
        self.expand_basis = expand_basis
        self.residual_tol = validate_nonnegative_tol(residual_tol, "residual_tol")
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be float32 or float64")
        self.U = np.empty((0, 0), dtype=self.dtype)
        self.s = np.empty(0, dtype=self.dtype)
        self.V: np.ndarray | None = None
        self.n_samples = 0

    @property
    def rank(self) -> int:
        """保持している特異値の数。"""
        return self.s.size

    @property
    def is_initialized(self) -> bool:
        """初期化済みかどうか。"""
        return self.n_samples > 0

    def copy(self) -> Self:
        """更新状態を複製する。

        Returns
        -------
        Self
            元のインスタンスとは独立に更新できる複製。
        """
        return deepcopy(self)

    def _require_initialized(self) -> None:
        if not self.is_initialized:
            raise RuntimeError("SVD has not been initialized")

    def _array(self, x: npt.ArrayLike, name: str, ndim: int = 2) -> np.ndarray:
        if np.iscomplexobj(x):
            raise ValueError(f"{name} must be real")
        a = np.asarray(x, dtype=self.dtype)
        if a.ndim != ndim or not a.size or not np.isfinite(a).all():
            raise ValueError(f"{name} must be a non-empty finite {ndim}D array")
        return a

    def _columns(self, x: npt.ArrayLike) -> np.ndarray:
        a = np.asarray(x)
        return self._array(a[:, None] if a.ndim == 1 else a, "columns")

    def _svd(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return trunc_svd(
            a, criterion=self.criterion, threshold=self.threshold, max_rank=self.max_rank
        )

    def _set_initial(
        self,
        u: np.ndarray,
        s: np.ndarray,
        v: np.ndarray | None,
        n: int,
    ) -> None:
        self.U, self.s = u.copy(), s.copy()
        self.V = v.copy() if v is not None else None
        self.n_samples = n

    def _load_factors(
        self,
        U: npt.ArrayLike,
        s: npt.ArrayLike,
        v: np.ndarray | None,
        n: int,
        *,
        store_v: bool,
    ) -> None:
        u = self._array(U, "U")
        values = self._array(s, "s", ndim=1)
        r = values.size
        if u.shape[1] != r or r > min(u.shape[0], n) or (v is not None and v.shape != (n, r)):
            raise ValueError("incompatible shapes of U, s, V and n_samples")
        if np.any(values < 0) or np.any(np.diff(values) > 0):
            raise ValueError("s must be non-negative and sorted in descending order")
        if self.max_rank is not None and r > self.max_rank:
            raise ValueError("supplied rank exceeds max_rank")
        self._set_initial(u, values, v if store_v else None, n)

    def reconstruct(self) -> np.ndarray:
        """現在の SVD から行列を復元する。

        Returns
        -------
        ndarray of shape (n_features, n_samples)
            保存順に並べた ``(U * s) @ V.T``。

        Raises
        ------
        RuntimeError
            未初期化の場合、または右特異ベクトルを保存していない場合。
        """
        self._require_initialized()
        if self.V is None:
            raise RuntimeError("reconstruction requires store_v=True")
        return (self.U * self.s) @ self.V.T

    def expand_rows(self, new_dim: int) -> None:
        """ランクを変えずに左特異ベクトルの末尾にゼロ行を追加する。

        Parameters
        ----------
        new_dim : int
            拡張後の行数。現在の行数以上の値を指定する。
        """
        self._require_initialized()
        rows = _validate_positive_integer(new_dim, "new_dim")
        current = self.U.shape[0]
        if rows is None or rows < current:
            raise ValueError(f"new_dim must be at least {current}")
        if rows > current:
            self.U = np.pad(self.U, ((0, rows - current), (0, 0)))

    def _check_rows(self, rows: int) -> None:
        if rows != self.U.shape[0]:
            raise ValueError(f"expected input dimension {self.U.shape[0]}, got {rows}")

    def apply_left_transform(self, R: npt.ArrayLike) -> np.ndarray:
        """現在の分解を左からの線形変換に合わせて更新する。

        Parameters
        ----------
        R : array-like of shape (new_dim, n_features)
            現在の行列 A を ``R @ A`` に変換する行列。

        Returns
        -------
        right : ndarray of shape (old_rank, new_rank)
            右特異ベクトルの更新因子。``V_new = V_old @ right`` を満たす。
        """
        self._require_initialized()
        transform = self._array(R, "R")
        self._check_rows(transform.shape[1])
        left, s, vt = self._svd((transform @ self.U) * self.s)
        if self.V is not None:
            self.V = self.V @ vt.T
        self.U, self.s = left, s
        return vt.T

    def _project(
        self, basis: np.ndarray, x: np.ndarray, *, expand: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """列を基底に射影し、必要に応じて独立な残差方向を追加する。

        Parameters
        ----------
        basis : ndarray
            列が正規直交する基底行列。
        x : ndarray
            射影する列を並べた行列。
        expand : bool
            残差方向を基底に追加するかどうか。

        Returns
        -------
        basis_out : ndarray
            更新後の基底行列。
        coords : ndarray
            更新後の基底に関する x の座標。
        """
        coeff = basis.T @ x
        room = basis.shape[0] - basis.shape[1]
        if not expand or room == 0:
            return basis, coeff

        # ほぼ従属な列を正規化する前に再射影して直交性の劣化を抑える。
        residual = x - basis @ coeff
        correction = basis.T @ residual
        residual -= basis @ correction
        coeff += correction
        tol = self.residual_tol
        if tol is None:
            tol = _numerical_rank_rtol(max(basis.shape[0], x.shape[1]), self.dtype)
        if x.shape[1] == 1:
            length = norm(residual[:, 0])
            if length <= tol * norm(x[:, 0]):
                return basis, coeff
            q = residual / length
        else:
            # 列ごとに正規化して、スケールが異なる列と従属列を扱う。
            scales = np.array([norm(col) for col in x.T], dtype=self.dtype)
            scales[scales == 0] = 1
            q, r, _ = qr(residual / scales, mode="economic", pivoting=True)
            count = min(room, int(np.count_nonzero(np.abs(np.diag(r)) > tol)))
            if count == 0:
                return basis, coeff
            q = q[:, :count]
        return np.hstack((basis, q)), np.vstack((coeff, q.T @ residual))


class OnlineSVD(_BaseOnlineSVD):
    """列をサンプルとする実行列の SVD を列追加によって逐次更新する。

    Parameters
    ----------
    rho : float, default=1.0
        1 列追加するたびに過去の列に掛ける忘却係数。0 より大きく 1 以下。
    criterion : SVDTruncationCriterion, default="none"
        初期行列と更新時の小行列に適用する ``trunc_svd`` の打ち切り基準。
    threshold : float, optional
        打ち切りの閾値。``"none"`` と ``"numerical_rank"`` では指定しない。
    max_rank : int, optional
        保持する特異値の個数の上限。
    store_v : bool, default=False
        右特異ベクトルを保存するかどうか。行列の復元には True が必要。
    expand_basis : bool, default=True
        新しい列の残差方向を左特異空間に追加するかどうか。
        False の場合は既存の左特異空間内で更新する。
    residual_tol : float, optional
        基底に追加する残差の相対閾値。省略時は行列サイズと
        計算精度から決める。
    dtype : dtype-like, default=np.float64
        計算に用いる浮動小数点型。np.float32 または np.float64。

    Attributes
    ----------
    U : ndarray of shape (n_features, rank)
        左特異ベクトル。
    s : ndarray of shape (rank,)
        降順の特異値。
    V : ndarray of shape (n_samples, rank) or None
        右特異ベクトル。``store_v=False`` の場合は None。
    n_samples : int
        初期化時の列と追加した列の総数。

    Notes
    -----
    初期化時の各列には同じ重みを与える。更新時の打ち切り誤差は累積し得る。
    入力の行数を増やす場合は、更新前に ``expand_rows`` を呼ぶ。
    """

    def __init__(
        self,
        *,
        rho: float = 1.0,
        criterion: SVDTruncationCriterion = "none",
        threshold: float | None = None,
        max_rank: int | None = None,
        store_v: bool = False,
        expand_basis: bool = True,
        residual_tol: float | None = None,
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        super().__init__(
            criterion=criterion, threshold=threshold, max_rank=max_rank,
            expand_basis=expand_basis, residual_tol=residual_tol, dtype=dtype,
        )
        if not 0.0 < rho <= 1.0:
            raise ValueError(f"rho must satisfy 0 < rho <= 1, got {rho}")
        self._rho = float(rho)
        if not isinstance(store_v, (bool, np.bool_)):
            raise TypeError("store_v must be boolean")
        self.store_v = store_v

    @property
    def rho(self) -> float:
        """1 列あたりの忘却係数。"""
        return self._rho

    def initialize(self, matrix: npt.ArrayLike) -> Self:
        """初期行列の SVD で既存の状態を置き換える。

        Parameters
        ----------
        matrix : array-like of shape (n_features, n_samples) or (n_features,)
            各列を等重みで取り込む初期行列。1 次元配列は単一列として扱う。

        Returns
        -------
        self : Self
            初期化したインスタンス。
        """
        a = self._columns(matrix)
        u, s, vt = self._svd(a)
        self._set_initial(u, s, vt.T if self.store_v else None, a.shape[1])
        return self

    def initialize_from_svd(
        self,
        U: npt.ArrayLike,
        s: npt.ArrayLike,
        V: npt.ArrayLike | None = None,
        *,
        n_samples: int | None = None,
    ) -> Self:
        """既知の SVD 因子を再分解・再打ち切りせずに取り込む。

        Parameters
        ----------
        U : array-like of shape (n_features, rank)
            正規直交する左特異ベクトル。
        s : array-like of shape (rank,)
            降順に並べた非負の特異値。
        V : array-like of shape (n_samples, rank), optional
            正規直交する右特異ベクトル。``store_v=True`` の場合は必須。
        n_samples : int, optional
            元の行列の列数。V を省略する場合は必須。
            V も指定する場合はその行数と一致させる。

        Returns
        -------
        self : Self
            初期化したインスタンス。
        """
        u = self._array(U, "U")
        values = self._array(s, "s", ndim=1)
        v = self._array(V, "V") if V is not None else None
        if self.store_v and v is None:
            raise ValueError("V is required when store_v=True")
        n = _validate_positive_integer(n_samples, "n_samples")
        if n is None:
            if v is None:
                raise ValueError("n_samples is required when V is omitted")
            n = v.shape[0]
        self._load_factors(U, s, v, n, store_v=self.store_v)
        return self

    def append(self, x: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """列または列ブロックを追加する。

        Parameters
        ----------
        x : array-like of shape (n_features,) or (n_features, n_new)
            追加するサンプル。初回も含め、左から 1 列ずつ追加する場合と
            同じ忘却係数を適用し、ブロック全体で SVD を 1 回計算する。

        Returns
        -------
        u_small : ndarray
            更新用の小行列の左特異ベクトル。
        vt_small : ndarray
            小行列の右特異ベクトルの転置。``store_v=False`` でも返す。
            更新後は ``V_new = block_diag(V_old, I) @ vt_small.T`` となる。

        Notes
        -----
        未初期化の場合は重み付けした入力行列の SVD で初期化し、
        その左特異ベクトルと右特異ベクトルの転置を返す。
        """
        columns = self._columns(x)
        width = columns.shape[1]
        if width > 1 and self.rho != 1.0:
            columns = columns * forgetting_weights(width, self.rho, dtype=self.dtype)
        if not self.is_initialized:
            u, s, vt = self._svd(columns)
            self._set_initial(u, s, vt.T if self.store_v else None, width)
            return u, vt

        self._check_rows(columns.shape[0])
        basis, coords = self._project(self.U, columns, expand=self.expand_basis)
        small = np.zeros((basis.shape[1], self.rank + width), dtype=self.dtype)
        small[np.diag_indices(self.rank)] = self.s * (self.rho ** width)
        small[:, self.rank:] = coords
        u, s, vt = self._svd(small)
        if self.V is not None:
            self.V = np.vstack((self.V @ vt[:, :self.rank].T, vt[:, self.rank:].T))
        self.U, self.s = basis @ u, s
        self.n_samples += width
        return u, vt


class WindowedSVD(_BaseOnlineSVD):
    """固定長のウィンドウで最古の列を置換しながら SVD を更新する。

    Parameters
    ----------
    window_size : int
        ウィンドウに保持する列数。初期化時にこの列数のデータが必要。
    criterion : SVDTruncationCriterion, default="none"
        初期行列と更新時の小行列に適用する ``trunc_svd`` の打ち切り基準。
    threshold : float, optional
        打ち切りの閾値。``"none"`` と ``"numerical_rank"`` では指定しない。
    max_rank : int, optional
        保持する特異値の個数の上限。
    expand_basis : bool, default=True
        新しい列の残差方向を左特異空間に追加するかどうか。
        False の場合は既存の左特異空間内で更新する。
    residual_tol : float, optional
        基底に追加する残差の相対閾値。省略時は行列サイズと
        計算精度から決める。
    refresh_step : int, optional
        保存行列から SVD を再計算する置換回数の間隔。
        省略時は ``refresh()`` を呼んだときだけ再計算する。
    revise_old_column : {"stored", "svd"}, default="stored"
        新しい列との差を取るときに使う旧列。``"stored"`` は保存列、
        ``"svd"`` は現在の SVD から復元した近似列を使う。
    dtype : dtype-like, default=np.float64
        計算に用いる浮動小数点型。np.float32 または np.float64。

    Attributes
    ----------
    U : ndarray of shape (n_features, rank)
        左特異ベクトル。
    s : ndarray of shape (rank,)
        降順の特異値。
    V : ndarray of shape (window_size, rank)
        右特異ベクトル。
    matrix : ndarray of shape (n_features, window_size)
        ウィンドウ内の保存行列。
    n_samples : int
        初期化前は 0、初期化後は ``window_size``。
    next_slot : int
        次の ``append`` で置換する最古の列の位置。

    Notes
    -----
    初期化後の ``matrix`` と ``reconstruct()`` の列、``V`` の行は保存位置順。
    古い順に取り出すには ``chronological_indices()`` を使う。
    """

    def __init__(
        self,
        window_size: int,
        *,
        criterion: SVDTruncationCriterion = "none",
        threshold: float | None = None,
        max_rank: int | None = None,
        expand_basis: bool = True,
        residual_tol: float | None = None,
        refresh_step: int | None = None,
        revise_old_column: Literal["stored", "svd"] = "stored",
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        super().__init__(
            criterion=criterion, threshold=threshold, max_rank=max_rank,
            expand_basis=expand_basis, residual_tol=residual_tol, dtype=dtype,
        )
        size = _validate_positive_integer(window_size, "window_size")
        if size is None:
            raise ValueError("window_size is required")
        self.window_size = size
        self.refresh_step = _validate_positive_integer(refresh_step, "refresh_step")
        if revise_old_column not in ("stored", "svd"):
            raise ValueError("revise_old_column must be 'stored' or 'svd'")
        self.revise_old_column = revise_old_column
        self.matrix = np.empty((0, 0), dtype=self.dtype)
        self.next_slot = 0
        self._since_refresh = 0

    def _reset_window(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        self.next_slot = 0
        self._since_refresh = 0

    def initialize(self, matrix: npt.ArrayLike) -> Self:
        """ウィンドウ全体を一括初期化する。

        Parameters
        ----------
        matrix : array-like of shape (n_features, window_size)
            古い順に列を並べた初期行列。

        Returns
        -------
        self : Self
            初期化したインスタンス。
        """
        a = self._columns(matrix)
        if a.shape[1] != self.window_size:
            raise ValueError(f"expected exactly {self.window_size} columns, got {a.shape[1]}")
        u, s, vt = self._svd(a)
        self._set_initial(u, s, vt.T, self.window_size)
        self._reset_window(a.copy())
        return self

    def initialize_from_svd(
        self, U: npt.ArrayLike, s: npt.ArrayLike, V: npt.ArrayLike
    ) -> Self:
        """ウィンドウ全体の SVD から初期化し、復元した行列を保存する。

        Parameters
        ----------
        U : array-like of shape (n_features, rank)
            正規直交する左特異ベクトル。
        s : array-like of shape (rank,)
            降順に並べた非負の特異値。
        V : array-like of shape (window_size, rank)
            正規直交する右特異ベクトル。各行は古い順に並べたサンプルに対応する。

        Returns
        -------
        self : Self
            初期化したインスタンス。
        """
        v = self._array(V, "V")
        if v.shape[0] != self.window_size:
            raise ValueError(f"expected exactly {self.window_size} rows in V, got {v.shape[0]}")
        self._load_factors(U, s, v, self.window_size, store_v=True)
        self._reset_window(self.reconstruct())
        return self

    def chronological_indices(self) -> np.ndarray:
        """保存列を時系列順に取り出す添字を返す。

        Returns
        -------
        ndarray of shape (window_size,)
            最古の列から最新の列までの保存位置。
        """
        self._require_initialized()
        return (self.next_slot + np.arange(self.window_size)) % self.window_size

    def refresh(self) -> None:
        """列の配置を維持して SVD を再計算する。固定基底時はその空間内で行う。"""
        self._require_initialized()
        if self.expand_basis:
            left, s, vt = self._svd(self.matrix)
        else:
            u, s, vt = self._svd(self.U.T @ self.matrix)
            left = self.U @ u
        self.U, self.s, self.V = left, s, vt.T
        self._since_refresh = 0

    def _after_update(self) -> None:
        self._since_refresh += 1
        if self._since_refresh == self.refresh_step:
            self.refresh()

    def expand_rows(self, new_dim: int) -> None:
        """ランクを変えずに左特異ベクトルと保存行列の末尾にゼロ行を追加する。

        Parameters
        ----------
        new_dim : int
            拡張後の行数。現在の行数以上の値を指定する。
        """
        super().expand_rows(new_dim)
        extra = self.U.shape[0] - self.matrix.shape[0]
        if extra:
            self.matrix = np.pad(self.matrix, ((0, extra), (0, 0)))

    def apply_left_transform(self, R: npt.ArrayLike) -> np.ndarray:
        """現在の分解と保存行列を左からの線形変換に合わせて更新する。

        Parameters
        ----------
        R : array-like of shape (new_dim, n_features)
            現在の行列 A を ``R @ A`` に変換する行列。

        Returns
        -------
        right : ndarray of shape (old_rank, new_rank)
            右特異ベクトルの更新因子。``V_new = V_old @ right`` を満たす。
        """
        transform = self._array(R, "R")
        right = super().apply_left_transform(transform)
        self.matrix = transform @ self.matrix
        return right

    def append(self, x: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """最古の列を置換し、次の置換位置へ進める。

        Parameters
        ----------
        x : array-like of shape (n_features,) or (n_features, 1)
            置換後の列。

        Returns
        -------
        u_small : ndarray
            置換に用いた小行列の左特異ベクトル。
        vt_small : ndarray
            小行列の右特異ベクトルの転置。自動再計算が行われる場合も、
            両因子は再計算前のもの。

        Raises
        ------
        RuntimeError
            ウィンドウを初期化していない場合。
        """
        factors = self.replace_column(self.next_slot, x)
        self.next_slot = (self.next_slot + 1) % self.window_size
        return factors

    def replace_column(self, index: int, x: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """最古列の位置を変えずに指定した列を置換する。

        Parameters
        ----------
        index : int
            保存行列での列番号。時系列順の番号とは異なる場合がある。
        x : array-like of shape (n_features,) or (n_features, 1)
            置換後の列。

        Returns
        -------
        u_small : ndarray
            置換に用いた小行列の左特異ベクトル。
        vt_small : ndarray
            小行列の右特異ベクトルの転置。自動再計算が行われる場合も、
            両因子は再計算前のもの。

        Notes
        -----
        新旧の列の差を使い、``A + (x - old) e_index.T`` のランク 1 更新を行う。
        右側の基底にも残差方向が加わることがある。
        """
        self._require_initialized()
        assert self.V is not None
        slot = operator.index(index)
        if not 0 <= slot < self.n_samples:
            raise IndexError("slot is outside the active window")
        col = self._columns(x)
        if col.shape[1] != 1:
            raise ValueError("replace_column requires a single column")
        self._check_rows(col.shape[0])
        if self.revise_old_column == "svd":
            old = self.U @ (self.s * self.V[slot])
        else:
            old = self.matrix[:, slot]
        delta = col - old[:, None]
        unit = np.zeros((self.n_samples, 1), dtype=self.dtype)
        unit[slot] = 1
        left, a = self._project(self.U, delta, expand=self.expand_basis)
        right, b = self._project(self.V, unit, expand=True)
        small = a @ b.T
        small[np.diag_indices(self.rank)] += self.s
        u, s, vt = self._svd(small)
        self.U, self.s, self.V = left @ u, s, right @ vt.T
        self.matrix[:, slot] = col[:, 0]
        self._after_update()
        return u, vt
