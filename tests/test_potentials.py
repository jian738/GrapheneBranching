import numpy as np
import pytest

from dirac.grid import fft2, ifft2, make_grid
from dirac.potentials import absorbing_layer, gaussian_bump, gaussian_random_potential, smooth_window_x


def test_gaussian_bump_peak_width_and_reality(grid):
    x0, y0 = grid.x[60], grid.y[70]
    V = gaussian_bump(grid, x0, y0, width=3.0, height=0.1)
    assert V.dtype == np.float64 and V.shape == grid.shape
    assert V[70, 60] == pytest.approx(0.1, rel=1e-15)
    j = int(round(3.0 / grid.dx))
    r = grid.x[60 + j] - x0
    assert V[70, 60 + j] == pytest.approx(0.1 * np.exp(-r**2 / 18.0), rel=1e-13)


def test_gaussian_bump_rejects_bad_width(grid):
    with pytest.raises(ValueError):
        gaussian_bump(grid, 0.0, 0.0, width=0.0, height=1.0)


# --- random potential -----------------------------------------------------------------------------------------

def test_random_potential_reproducible_real_and_exactly_normalized(grid):
    V1 = gaussian_random_potential(grid, xi=9.0, v_rms=0.1, seed=3)
    V2 = gaussian_random_potential(grid, xi=9.0, v_rms=0.1, seed=3)
    V3 = gaussian_random_potential(grid, xi=9.0, v_rms=0.1, seed=4)
    assert V1.dtype == np.float64 and V1.shape == grid.shape
    assert np.array_equal(V1, V2), "same seed must give a bitwise-identical field"
    assert not np.allclose(V1, V3)
    assert abs(V1.mean()) < 1e-15
    assert abs(np.sqrt(np.mean(V1**2)) - 0.1) < 1e-14


def test_amplitude_only_rescales_the_same_landscape(grid):
    """Common random numbers across the ε sweep: one seed, same shape, different height."""
    a = gaussian_random_potential(grid, xi=9.0, v_rms=0.05, seed=11)
    b = gaussian_random_potential(grid, xi=9.0, v_rms=0.10, seed=11)
    assert np.max(np.abs(b - 2 * a)) < 1e-15


def test_correlation_function_matches_gaussian():
    """Averaged over seeds, C(r)/C(0) along x and y matches exp(−r²/2ξ²) (the defining convention of ξ)."""
    g = make_grid(243, 243, 0.785)
    xi = 6.0
    acc = np.zeros(g.shape)
    for seed in range(40):
        V = gaussian_random_potential(g, xi, 1.0, seed)
        acc += ifft2(np.abs(fft2(V)) ** 2).real / V.size  # periodic autocorrelation
    C = acc / acc[0, 0]
    for j in (4, 8, 12):  # lags of 3.1, 6.3, 9.4 ≈ 0.5ξ, 1ξ, 1.6ξ
        r = j * g.dx
        expected = np.exp(-r**2 / (2 * xi**2))
        assert abs(C[0, j] - expected) < 0.03, f"x-lag {r:.1f}: {C[0, j]:.3f} vs {expected:.3f}"
        assert abs(C[j, 0] - expected) < 0.03, f"y-lag {r:.1f}: {C[j, 0]:.3f} vs {expected:.3f}"


def test_random_potential_rejects_bad_parameters(grid):
    with pytest.raises(ValueError):
        gaussian_random_potential(grid, xi=0.0, v_rms=0.1, seed=0)
    with pytest.raises(ValueError):
        gaussian_random_potential(grid, xi=5.0, v_rms=-0.1, seed=0)


# --- taper and absorber ---------------------------------------------------------------------------------------

def test_smooth_window_zero_outside_one_inside(grid):
    x_on, x_off, ramp = grid.x[20], grid.x[110], 5.0
    w = smooth_window_x(grid, x_on, x_off, ramp)
    assert w.shape == (grid.nx,)
    assert np.all(w[grid.x <= x_on] == 0) and np.all(w[grid.x >= x_off] == 0)
    inside = (grid.x >= x_on + ramp) & (grid.x <= x_off - ramp)
    assert np.all(w[inside] == 1)
    assert np.all((w >= 0) & (w <= 1))
    with pytest.raises(ValueError):
        smooth_window_x(grid, 10.0, 15.0, 5.0)


def test_absorbing_layer_shape(grid):
    width, strength = 10.0, 0.3
    W = absorbing_layer(grid, width, strength)
    assert W.shape == grid.shape and np.all(W >= 0)
    d = np.minimum(grid.x - grid.x[0], grid.x[0] + grid.Lx - grid.x)
    assert np.all(W[:, d >= width] == 0)
    assert W[0, 0] == pytest.approx(strength)  # at the periodic boundary
    j = int(np.argmin(np.abs(d[: grid.nx // 2] - width / 2)))
    assert W[0, j] == pytest.approx(strength * ((width - d[j]) / width) ** 2)
    assert np.array_equal(W[0], W[-1])  # independent of y
    with pytest.raises(ValueError):
        absorbing_layer(grid, grid.Lx, 0.3)
