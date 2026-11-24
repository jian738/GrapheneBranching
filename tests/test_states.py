import numpy as np
import pytest

from dirac.grid import fft2, inner, norm2
from dirac.states import (band_projection, band_weights, centroid, expected_velocity, gaussian_front,
                          gaussian_packet, lower_cone_spinor, upper_cone_spinor)

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def _sigma_dot_k(kx, ky):
    return kx * SX[:, :, None] + ky * SY[:, :, None]


def test_cone_spinors_are_eigenvectors_of_sigma_dot_k(rng):
    kx, ky = rng.uniform(-3, 3, (2, 40))
    u, l = upper_cone_spinor(kx, ky), lower_cone_spinor(kx, ky)
    H = _sigma_dot_k(kx, ky)
    kabs = np.hypot(kx, ky)
    assert np.max(np.abs(np.einsum("abn,bn->an", H, u) - kabs * u)) < 1e-13
    assert np.max(np.abs(np.einsum("abn,bn->an", H, l) + kabs * l)) < 1e-13


def test_cone_spinors_orthonormal_and_finite_at_k_zero():
    u, l = upper_cone_spinor(0.0, 0.0), lower_cone_spinor(0.0, 0.0)
    assert np.all(np.isfinite(u)) and np.all(np.isfinite(l))
    assert np.isclose(np.vdot(u, u), 1) and np.isclose(np.vdot(l, l), 1) and abs(np.vdot(u, l)) < 1e-15


def test_band_projection_complete_and_orthogonal(grid, rng):
    psi = rng.normal(size=(2,) + grid.shape) + 1j * rng.normal(size=(2,) + grid.shape)
    up, low = band_projection(psi, grid)
    assert np.max(np.abs(up + low - psi)) < 1e-12
    assert abs(inner(up, low, grid)) < 1e-10 * norm2(psi, grid)
    w_up, w_low = band_weights(psi, grid)
    assert np.isclose(w_up + w_low, norm2(psi, grid), rtol=1e-12)
    assert np.isclose(w_up, norm2(up, grid), rtol=1e-12)


def test_band_functions_reject_two_valley_states(grid):
    with pytest.raises(ValueError):
        band_weights(np.zeros((2, 2) + grid.shape, dtype=np.complex128), grid)


def test_front_is_normalized_y_uniform_and_on_upper_cone(grid, front):
    assert abs(norm2(front, grid) - 1) < 1e-12  # summation round-off ~ sqrt(N)·eps ≈ 2e-14
    density = np.sum(np.abs(front) ** 2, axis=0)
    assert np.max(np.abs(density - density[:1])) < 1e-14 * density.max()  # same at every y
    w_up, w_low = band_weights(front, grid)
    assert w_low < 1e-28 and abs(w_up - 1) < 1e-12


def test_front_centroid_and_velocity(grid, quick_cfg, front):
    x_c, _ = centroid(front, grid)
    assert abs(x_c - quick_cfg["front"]["x0"]) < 1e-10
    vx, vy = expected_velocity(front, grid)
    assert abs(vx - 1) < 1e-12 and abs(vy) < 1e-12  # every component has kx > 0, ky = 0


def test_front_width_matches_sigma(grid, quick_cfg, front):
    density = np.sum(np.abs(front) ** 2, axis=0)[0]  # one y row
    x0, sigma = quick_cfg["front"]["x0"], quick_cfg["front"]["sigma_x"]
    var = np.sum(density * (grid.x - x0) ** 2) / np.sum(density)
    assert np.isclose(np.sqrt(var), sigma, rtol=1e-6)


def test_packet_centroid_is_envelope_centre_plus_berry_shift(grid, quick_cfg, packet):
    """Known answer: <r> = r0 + <A>, A(k) = i<u|grad_k u> = (ky, -kx)/(2|k|^2) for u = (1, e^{i theta})/sqrt 2.
    (First found as a 0.25 offset in x when this test wrongly expected the centroid at r0.)"""
    p = quick_cfg["packet"]
    w = np.sum(np.abs(fft2(packet)) ** 2, axis=0)  # pure upper-cone state, so this is |c_up(k)|^2
    k2 = grid.KX**2 + grid.KY**2
    ax = np.divide(grid.KY, 2 * k2, out=np.zeros_like(k2), where=k2 > 0)
    ay = np.divide(-grid.KX, 2 * k2, out=np.zeros_like(k2), where=k2 > 0)
    shift = np.array([np.sum(w * ax), np.sum(w * ay)]) / np.sum(w)
    x_c, y_c = centroid(packet, grid)
    assert abs(x_c - (p["x0"] + shift[0])) < 1e-8 and abs(y_c - (p["y0"] + shift[1])) < 1e-8
    assert abs(shift[0] - 0.25) < 0.01 and abs(shift[1] + np.sqrt(3) / 4) < 0.01  # ≈ (sin30, -cos30)/2


def test_packet_normalized_direction_and_speed(grid, quick_cfg, packet):
    p = quick_cfg["packet"]
    assert abs(norm2(packet, grid) - 1) < 1e-12
    vx, vy = expected_velocity(packet, grid)
    assert np.isclose(np.arctan2(vy, vx), np.deg2rad(p["theta0_deg"]), atol=1e-10)
    assert 0.98 < np.hypot(vx, vy) < 1.0  # momentum spread makes ⟨k̂⟩ slightly shorter than 1
    assert band_weights(packet, grid)[1] < 1e-28


def test_lower_cone_state_moves_backwards(grid, packet):
    """σz maps the upper-cone spinor to the lower-cone spinor at every k, so the group velocity reverses."""
    flipped = np.einsum("ab,byx->ayx", SZ, packet)
    v_up, v_low = np.array(expected_velocity(packet, grid)), np.array(expected_velocity(flipped, grid))
    assert np.max(np.abs(v_low + v_up)) < 1e-12
    assert band_weights(flipped, grid)[0] < 1e-28


def test_directional_weights_known_cases(grid, front):
    from dirac.states import directional_weights

    right, left = directional_weights(front, grid)
    # The k-space Gaussian has a genuine tail at kx < 0, ≈ exp(−2(k0σx)²) ≈ 5e-20 per mode, so a few e-23
    # of the front really moves left; first written as < 1e-28, which is below what the state contains.
    assert abs(right - 1) < 1e-12 and left < 1e-20
    lower_cone_front = np.einsum("ab,byx->ayx", SZ, front)  # same kx > 0, lower cone: moves in −x
    right, left = directional_weights(lower_cone_front, grid)
    assert right < 1e-20 and abs(left - 1) < 1e-12
