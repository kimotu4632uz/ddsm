import numpy as np
import pytest

from ddsm.utils import OnlineSVD, WindowedSVD
from ddsm.utils.svd import trunc_svd


def check_svd(model, expected, tol=1e-11):
    assert model.n_samples == expected.shape[1]
    np.testing.assert_allclose(model.reconstruct(), expected, atol=tol, rtol=tol)
    np.testing.assert_allclose(model.U.T @ model.U, np.eye(model.rank), atol=tol)
    np.testing.assert_allclose(model.V.T @ model.V, np.eye(model.rank), atol=tol)
    s = np.linalg.svd(expected, compute_uv=False)
    np.testing.assert_allclose(model.s, s[:model.rank], atol=tol, rtol=tol)


@pytest.mark.parametrize("store_v", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_append_update_factors(store_v, dtype):
    data = np.random.default_rng(12).normal(size=(5, 11)).astype(dtype)
    model = OnlineSVD(store_v=store_v, dtype=dtype)
    assert not model.is_initialized
    _, vt = model.append(data[:, 0])
    v = vt.T
    for i in range(1, data.shape[1]):
        _, vt = model.append(data[:, i])
        v = np.vstack((v @ vt[:, :-1].T, vt[:, -1]))
        assert model.U.dtype == model.s.dtype == vt.dtype == dtype
        assert model.n_samples == i + 1
        np.testing.assert_allclose((model.U * model.s) @ v.T, data[:, :i+1], atol=1e-5)
    if store_v:
        check_svd(model, data, 1e-5)
    else:
        assert model.V is None
        with pytest.raises(RuntimeError, match="store_v"):
            model.reconstruct()


@pytest.mark.parametrize("scale", [1e-100, 1e-10, 1.0, 1e100])
def test_residual_is_relative(scale):
    x, y = scale * np.eye(2)
    model = OnlineSVD(store_v=True).initialize(x)
    model.append(x)
    assert model.rank == 1
    model.append(y)
    assert model.rank == 2
    np.testing.assert_allclose(model.reconstruct() / scale, [[1, 1, 0], [0, 0, 1]], atol=1e-12)


@pytest.mark.parametrize("options", [{"expand_basis": False}, {"residual_tol": 0.1}])
def test_projection_without_expansion(options):
    model = OnlineSVD(store_v=True, **options).initialize([1, 0])
    model.append([2, 0.1])
    check_svd(model, np.array([[1, 2], [0, 0]]))


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("window", [False, True])
def test_updates_require_matching_dimension(rows, window):
    model = WindowedSVD(2) if window else OnlineSVD(store_v=True, rho=0.8)
    model.initialize(np.eye(2))
    with pytest.raises(ValueError, match="input dimension"):
        model.append(np.ones(rows))
    with pytest.raises(ValueError, match="input dimension"):
        model.apply_left_transform(np.eye(rows))
    if window:
        with pytest.raises(ValueError, match="input dimension"):
            model.replace_column(0, np.ones(rows))
        np.testing.assert_array_equal(model.matrix, np.eye(2))
        assert model.next_slot == 0
    check_svd(model, np.eye(2))


def test_expand_rows_preserves_window_and_factors():
    model = WindowedSVD(2, max_rank=1)
    with pytest.raises(RuntimeError):
        model.expand_rows(3)
    model.initialize(np.eye(2))
    model.append([3., 0.])
    old = model.copy()
    model.expand_rows(4)
    model.expand_rows(4)
    np.testing.assert_array_equal(model.U, np.vstack((old.U, np.zeros((2, 1)))))
    np.testing.assert_array_equal(model.matrix, np.vstack((old.matrix, np.zeros((2, 2)))))
    np.testing.assert_array_equal(model.s, old.s)
    np.testing.assert_array_equal(model.V, old.V)
    assert model.next_slot == old.next_slot
    assert model.n_samples == old.n_samples
    for invalid in (3, 4.5, None):
        with pytest.raises(ValueError, match="new_dim"):
            model.expand_rows(invalid)


def test_dependent_block_and_row_growth():
    model = OnlineSVD(store_v=True).initialize([1, 0])
    data = np.array([[1, 0, 0, 2], [0, 1, 2, 3], [0, 0, 0, 0]])
    model.expand_rows(3)
    model.append(data[:, 1:])
    assert model.rank == 2
    check_svd(model, data)
    model.append([0, 0, 1])
    check_svd(model, np.column_stack((data, [0, 0, 1])))


@pytest.mark.parametrize("criterion, threshold", [
    ("none", None), ("relative", 0.1), ("absolute", 0.4), ("cumulative", 0.9),
    ("energy", 0.8), ("frobenius", 0.2), ("frobenius_absolute", 0.4),
    ("numerical_rank", None),
])
def test_append_matches_batch_truncation(criterion, threshold):
    a = np.diag([3., 2., 0.3])
    opts = dict(criterion=criterion, threshold=threshold, max_rank=2)
    model = OnlineSVD(store_v=True, **opts).initialize(a[:, :1])
    model.append(a[:, 1:])
    u, s, vt = trunc_svd(a, **opts)
    np.testing.assert_allclose(model.s, s)
    np.testing.assert_allclose(model.reconstruct(), (u * s) @ vt, atol=1e-12)


@pytest.mark.parametrize("window", [False, True])
def test_initialize_from_svd_and_transform(window):
    rng = np.random.default_rng(10)
    a = rng.normal(size=(4, 6))
    u, s, vt = trunc_svd(a)
    model = WindowedSVD(6) if window else OnlineSVD(store_v=True, rho=0.8)
    model.initialize_from_svd(u, s, vt.T)
    old = model.copy()
    transform = rng.normal(size=(3, 5))
    model.expand_rows(5)
    right = model.apply_left_transform(transform)
    expected = transform[:, :4] @ a
    check_svd(model, expected)
    np.testing.assert_allclose(model.V, old.V @ right)
    if window:
        model.refresh()
        check_svd(model, expected)
    check_svd(old, a)
    np.testing.assert_allclose((u * s) @ vt, a, atol=1e-12)


def test_import_compact_svd_requires_sample_count_without_v():
    with pytest.raises(ValueError, match="n_samples is required"):
        OnlineSVD().initialize_from_svd(np.eye(2), [2, 1])


@pytest.mark.parametrize("n_samples", [None, 5])
def test_import_compact_svd_checks_sample_count_before_discarding_v(n_samples):
    model = OnlineSVD()
    v = np.eye(5, 2)
    model.initialize_from_svd(np.eye(2), [2, 1], v, n_samples=n_samples)
    assert model.n_samples == 5
    assert model.V is None
    with pytest.raises(ValueError, match="n_samples"):
        model.initialize_from_svd(np.eye(2), [2, 1], v, n_samples=4)
    assert model.n_samples == 5


def test_import_compact_svd():
    model = OnlineSVD().initialize_from_svd(np.eye(2), [2, 1], n_samples=20)
    model.append([1, 0])
    assert model.n_samples == 21
    assert model.V is None
    np.testing.assert_allclose(model.s, [np.sqrt(5), 1])


def test_window_requires_initialization():
    model = WindowedSVD(2)
    assert not isinstance(model, OnlineSVD)
    assert not hasattr(model, "rho")
    assert not hasattr(model, "store_v")
    with pytest.raises(RuntimeError):
        model.append([1., 0.])
    with pytest.raises(RuntimeError):
        model.chronological_indices()
    assert not model.is_initialized


@pytest.mark.parametrize("width", [1, 3])
def test_window_requires_exact_width(width):
    model = WindowedSVD(2).initialize(np.eye(2))
    model.append([2., 0.])
    with pytest.raises(ValueError, match="exactly"):
        model.initialize(np.eye(width))
    with pytest.raises(ValueError, match="exactly"):
        model.initialize_from_svd(np.eye(width), np.ones(width), np.eye(width))
    with pytest.raises(ValueError, match="single column"):
        model.append(np.eye(2))
    assert model.next_slot == 1
    check_svd(model, np.diag([2., 1.]))


def test_window_reinitialize_from_svd_resets_cursor_and_refresh_count():
    model = WindowedSVD(2, max_rank=1, refresh_step=2).initialize(np.eye(2))
    model.append([2., 0.])
    model.initialize_from_svd([[1.], [0.]], [3.], [[1.], [0.]])
    assert model.next_slot == 0
    np.testing.assert_array_equal(model.matrix, np.diag([3., 0.]))
    model.replace_column(1, [0., 2.])
    model.append([1., 0.])
    np.testing.assert_allclose(model.s, [2.])
    assert model.next_slot == 1


@pytest.mark.parametrize("rows, width", [(2, 5), (6, 3), (1, 1)])
@pytest.mark.parametrize("refresh_step", [None, 4])
def test_window_and_manual_replacement(rows, width, refresh_step):
    rng = np.random.default_rng(23)
    model = WindowedSVD(width, refresh_step=refresh_step)
    stream = list(rng.normal(size=(width, rows)))
    model.initialize(np.array(stream).T)
    for i in range(25):
        x = rng.normal(size=rows)
        model.append(x)
        stream.append(x)
        stream = stream[-width:]
        if i % 3 == 2:
            slot = model.next_slot
            stream[-1] = rng.normal(size=rows)
            model.replace_column(model.chronological_indices()[-1], stream[-1])
            assert model.next_slot == slot
        check_svd(model, model.matrix)
        np.testing.assert_allclose(model.matrix[:, model.chronological_indices()], np.array(stream).T)
    model.initialize(np.ones((rows, width)))
    assert model.next_slot == 0


@pytest.mark.parametrize("source", ["stored", "svd"])
def test_truncated_replacement_and_refresh(source):
    a = np.diag([3., 2.])
    model = WindowedSVD(2, max_rank=1, revise_old_column=source, refresh_step=2).initialize(a)
    model.replace_column(1, [0., 4.])
    # stored adds the difference 4 - 2, svd adds 4 - 0.
    assert model.s[0] == pytest.approx(3 if source == "stored" else 4)
    model.replace_column(0, [1., 0.])
    assert model.s[0] == pytest.approx(4)
    np.testing.assert_allclose(model.matrix, np.diag([1., 4.]))


def test_window_fixed_basis_and_refresh():
    model = WindowedSVD(2, expand_basis=False, max_rank=1).initialize([[1., 2.], [0., 0.]])
    model.append([4., 5.])
    model.refresh()
    check_svd(model, np.array([[4., 2.], [0., 0.]]))
    np.testing.assert_array_equal(model.chronological_indices(), [1, 0])


def test_window_row_growth_and_new_right_direction():
    model = WindowedSVD(3, criterion="numerical_rank").initialize([[1., 2., 3.]])
    model.expand_rows(2)
    model.replace_column(0, [2., 1.])
    check_svd(model, np.array([[2., 2., 3.], [1., 0., 0.]]))


@pytest.mark.parametrize("params", [
    {"criterion": "relative", "threshold": 1}, {"max_rank": 0},
    {"residual_tol": -1}, {"residual_tol": np.nan}, {"dtype": int},
])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        OnlineSVD(**params)


def test_invalid_updates_preserve_state():
    with pytest.raises(ValueError):
        WindowedSVD(0)
    with pytest.raises(ValueError):
        WindowedSVD(1, refresh_step=-1)
    model = WindowedSVD(2)
    with pytest.raises(RuntimeError):
        model.replace_column(0, [1])
    model.initialize(np.eye(2))
    with pytest.raises(ValueError):
        model.initialize(np.eye(3))
    with pytest.raises(IndexError):
        model.replace_column(2, [0, 0])
    with pytest.raises(ValueError):
        model.append([np.nan, 1])
    with pytest.raises(ValueError):
        model.append([0])
    with pytest.raises(TypeError):
        model.initialize_from_svd(np.eye(2), [1, 1])
    with pytest.raises(ValueError):
        model.initialize_from_svd(np.eye(2), [1], np.eye(2))
    check_svd(model, np.eye(2))


def test_projected_update_matches_svd_online_edmd_small_matrix():
    rng = np.random.default_rng(6)
    model = OnlineSVD(rho=0.9, expand_basis=False).initialize(rng.normal(size=(6, 3)))
    x = rng.normal(size=6)
    left = model.U.copy()
    small = np.column_stack((np.diag(0.9 * model.s), left.T @ x))
    u, vt = model.append(x)
    assert model.rank == 3
    np.testing.assert_allclose((u * model.s) @ vt, small, atol=1e-12)
    np.testing.assert_allclose(model.U, left @ u)
    np.testing.assert_allclose(model.U @ (vt[:, -1] / model.s), left @ np.linalg.pinv(small).T[:, -1])


def test_compact_transform_returns_right_factor():
    a = np.random.default_rng(7).normal(size=(4, 6))
    transform = np.diag([0.1, 1., 2., 0.5])
    u, s, vt = trunc_svd(a)
    model = OnlineSVD().initialize_from_svd(u, s, n_samples=6)
    right = model.apply_left_transform(transform)
    np.testing.assert_allclose((model.U * model.s) @ right.T @ vt, transform @ a, atol=1e-12)


@pytest.mark.parametrize("rho", [0, -0.1, 1.01, np.nan, np.inf])
def test_invalid_forgetting_factor(rho):
    with pytest.raises(ValueError, match="rho"):
        OnlineSVD(rho=rho)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_init", [0, 3])
def test_block_forgetting_matches_sequential_updates(dtype, n_init):
    data = np.random.default_rng(37).normal(size=(5, 9)).astype(dtype)
    original = data.copy()
    rho = 0.8
    block = OnlineSVD(rho=rho, store_v=True, dtype=dtype)
    if n_init:
        block.initialize(data[:, :n_init])
        check_svd(block, original[:, :n_init], tol=1e-5)
    sequential = block.copy()
    block.append(data[:, n_init:6])
    block.append(data[:, 6:])
    for x in data[:, n_init:].T:
        sequential.append(x)
    powers = np.minimum(np.arange(8, -1, -1), 9 - n_init)
    expected = original * rho ** powers
    tol = 1e-5 if dtype == np.float32 else 1e-12
    for model in (block, sequential):
        check_svd(model, expected, tol)
        assert model.s.dtype == dtype
    np.testing.assert_array_equal(data, original)


def test_forgetting_after_importing_compact_svd():
    model = OnlineSVD(rho=0.5).initialize_from_svd(np.eye(2), [4., 2.], n_samples=5)
    model.append(np.eye(2))
    expected = np.column_stack((0.5**2 * np.diag([4., 2.]), np.diag([0.5, 1.])))
    np.testing.assert_allclose(model.s, np.linalg.svd(expected, compute_uv=False))
    assert model.n_samples == 7


def test_failed_append_does_not_decay_state():
    model = OnlineSVD(rho=0.5, criterion="absolute", threshold=0.75, store_v=True)
    model.initialize(np.eye(2))
    with pytest.raises(ValueError):
        model.append([0., 0.])
    check_svd(model, np.eye(2))
