"""Magnetic strip: profile, gauge, flux, the return to zero, and unit conversions (no propagation)."""
import numpy as np
import pytest
from scipy import constants

from dirac.fields import b_code_to_tesla, beta_to_b, curl_z, strip_profile, strip_vector_potential

LAM = 2 * np.pi


def _strip(grid, b=2e-3):
    return strip_vector_potential(grid, b, x1=5 * LAM, x2=10 * LAM, edge=0.7 * LAM, x_reset=15.5 * LAM,
                                  reset_w=0.25 * LAM), b


def test_profile_is_a_top_hat():
    x = np.array([-100.0, 25.0, 150.0, 400.0])
    p = strip_profile(x, 0.0, 300.0, 10.0)
    assert p[0] == pytest.approx(0, abs=1e-8) and p[1] == pytest.approx(0.5 * (np.tanh(2.5) + 1), abs=1e-12)
    assert p[2] == pytest.approx(1, abs=1e-10) and p[3] == pytest.approx(0, abs=1e-8)


def test_vector_potential_is_in_landau_gauge_and_independent_of_y(grid):
    (Ax, Ay), _ = _strip(grid)
    assert np.all(Ax == 0)
    assert np.all(Ay == Ay[0:1, :])  # same row everywhere: Ay depends on x only
    assert Ay.shape == grid.shape and Ay.dtype == np.float64


def test_zero_before_the_strip_and_constant_b_times_w_after_it(grid):
    (_, Ay), b = _strip(grid)
    x = grid.x
    # tanh edges have exponential tails: at 4 edge widths from x1 the field is ~1e-5 of B w, so the bounds are 1e-4
    assert np.max(np.abs(Ay[0, x < 1 * LAM])) < 1e-4 * b * 5 * LAM  # launch region: no field
    after = (x > 12.5 * LAM) & (x < 14 * LAM)
    assert np.max(np.abs(Ay[0, after] - b * 5 * LAM)) < 2e-4 * b * 5 * LAM  # flux B·w outside the strip


def test_returns_to_zero_in_the_right_layer_so_the_fft_sees_a_periodic_field(grid):
    (_, Ay), b = _strip(grid)
    assert abs(Ay[0, -1] - Ay[0, 0]) < 1e-3 * b * 5 * LAM  # measured 5e-5: the reset is a tanh, so it has a tail too


def test_curl_recovers_the_profile_inside_the_physical_region(grid):
    (Ax, Ay), b = _strip(grid)
    B = curl_z(Ax, Ay, grid)
    inside = (grid.x > 1 * LAM) & (grid.x < 13 * LAM)  # away from the reset (a deliberate opposite-flux patch)
    want = b * strip_profile(grid.x[inside], 5 * LAM, 10 * LAM, 0.7 * LAM)
    assert np.max(np.abs(B[0, inside] - want)) < 5e-4 * b  # measured 2.4e-4 b: tanh tails and the spectral derivative


def test_total_flux_through_the_strip_is_b_times_w(grid):
    (_, Ay), b = _strip(grid)
    assert Ay[0, np.argmin(np.abs(grid.x - 13 * LAM))] == pytest.approx(b * 5 * LAM, rel=1e-4)


def test_beta_to_b_round_trip():
    assert beta_to_b(0.5, 200.0, k0=1.0) * 200.0 == pytest.approx(0.5)
    assert beta_to_b(0.1, 100.0, k0=2.0) * 100.0 / 2.0 == pytest.approx(0.1)


def test_tesla_conversion_matches_the_magnetic_length_formula():
    n_cm2, b = 1e12, 2e-3
    B = b_code_to_tesla(b, n_cm2)
    k0 = np.sqrt(np.pi * n_cm2 * 1e4)
    ell_nm = (1 / np.sqrt(b)) / k0 * 1e9  # ℓ_B = 1/√b code units, one code unit = 1/k0
    assert ell_nm == pytest.approx(25.66 / np.sqrt(B), rel=2e-3)
    assert B == pytest.approx(b * constants.hbar / constants.e * k0**2, rel=1e-12)
