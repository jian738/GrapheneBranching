import numpy as np
import pytest
import scipy.fft as sfft

from dirac.grid import check_state, fft2, ifft2, inner, make_grid, norm2


def test_even_sizes_rejected():
    with pytest.raises(ValueError, match="odd"):
        make_grid(64, 63, 0.5)
    with pytest.raises(ValueError, match="odd"):
        make_grid(63, 64, 0.5)
    with pytest.raises(ValueError):
        make_grid(63, 63, 0.0)


def test_every_k_has_exact_minus_k_partner(grid):
    """Needed for exact time reversal: K maps the mode at k to the mode at −k, which must exist on the grid."""
    for k in (grid.kx, grid.ky):
        n = k.size
        idx = np.arange(n)
        assert np.array_equal(k[(-idx) % n], -k)


def test_spacing_extent_and_dk(grid):
    assert np.allclose(np.diff(grid.x), grid.dx, rtol=0, atol=1e-12)
    assert grid.Lx == grid.nx * grid.dx and grid.Ly == grid.ny * grid.dx
    assert np.isclose(grid.kx[1], 2 * np.pi / grid.Lx, rtol=1e-14)
    assert grid.X.shape == grid.shape == (grid.ny, grid.nx)
    assert np.array_equal(grid.KX[0], grid.kx) and np.array_equal(grid.KY[:, 0], grid.ky)
    assert grid.dA == grid.dx**2


def test_grid_arrays_are_read_only(grid):
    with pytest.raises(ValueError):
        grid.X[0, 0] = 1.0


def test_fft_roundtrip_and_parseval(grid, rng):
    psi = rng.normal(size=(2,) + grid.shape) + 1j * rng.normal(size=(2,) + grid.shape)
    psik = fft2(psi)
    assert np.max(np.abs(ifft2(psik) - psi)) < 1e-13
    assert np.isclose(np.sum(np.abs(psik) ** 2) / (grid.nx * grid.ny), np.sum(np.abs(psi) ** 2), rtol=1e-12)


def test_threaded_fft_is_bitwise_identical_to_single_thread(grid, rng):
    psi = rng.normal(size=(2,) + grid.shape) + 1j * rng.normal(size=(2,) + grid.shape)
    assert np.array_equal(fft2(psi), sfft.fft2(psi, axes=(-2, -1), workers=1))


def test_inner_conjugates_first_argument(grid, rng):
    a = rng.normal(size=(2,) + grid.shape) + 1j * rng.normal(size=(2,) + grid.shape)
    b = rng.normal(size=(2,) + grid.shape) + 1j * rng.normal(size=(2,) + grid.shape)
    c = 0.3 - 0.7j
    assert np.isclose(inner(c * a, b, grid), np.conj(c) * inner(a, b, grid), rtol=1e-13)
    assert np.isclose(inner(a, b, grid), np.conj(inner(b, a, grid)), rtol=1e-13)
    assert np.isclose(norm2(a, grid), np.sum(np.abs(a) ** 2) * grid.dA, rtol=1e-13)
    with pytest.raises(ValueError):
        inner(a, b[0], grid)


def test_check_state_rejects_wrong_dtype_and_shape(grid):
    good = np.zeros((2,) + grid.shape, dtype=np.complex128)
    check_state(good, grid)
    check_state(np.zeros((2, 2) + grid.shape, dtype=np.complex128), grid)  # two-valley state is allowed
    with pytest.raises(TypeError):
        check_state(good.astype(np.complex64), grid)
    with pytest.raises(ValueError):
        check_state(np.zeros((3,) + grid.shape, dtype=np.complex128), grid)
    with pytest.raises(ValueError):
        check_state(np.zeros((2, 5, 5), dtype=np.complex128), grid)
