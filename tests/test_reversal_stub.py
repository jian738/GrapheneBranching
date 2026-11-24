"""★ Tests for the hand-written single-valley reversal T_v = iσy K (derivation A4).
They fail with NotImplementedError until single_valley_reversal is filled in."""
import numpy as np

from dirac.echo import single_valley_reversal as T
from dirac.grid import inner
from dirac.potentials import gaussian_bump
from dirac.propagate import apply_hamiltonian
from dirac.states import band_weights, expected_velocity


def _random_state(rng, grid):
    return rng.standard_normal((2,) + grid.shape) + 1j * rng.standard_normal((2,) + grid.shape)


def test_returns_new_complex128_array_and_leaves_input_unchanged(grid, packet):
    before = packet.copy()
    out = T(packet)
    assert out is not packet and out.dtype == np.complex128 and out.shape == packet.shape
    assert np.array_equal(packet, before)


def test_antiunitary(grid, rng):
    phi, psi = _random_state(rng, grid), _random_state(rng, grid)
    assert abs(inner(T(phi), T(psi), grid) - np.conj(inner(phi, psi, grid))) < 1e-10


def test_antilinear(grid, rng):
    psi, a = _random_state(rng, grid), 0.3 - 1.1j
    assert np.max(np.abs(T(a * psi) - np.conj(a) * T(psi))) < 1e-14


def test_squares_to_minus_one(grid, rng):
    psi = _random_state(rng, grid)
    assert np.max(np.abs(T(T(psi)) + psi)) < 1e-14


def test_flips_the_vector_potential_and_keeps_V_and_sigma_p(grid, packet, quick_cfg):
    """T H(V, A) T⁻¹ = H(V, −A), with T⁻¹ = −T because T² = −1. Residual from the spectral H on an odd grid."""
    V = gaussian_bump(grid, **{k: quick_cfg["bump"][k] for k in ("x0", "y0", "width", "height")})
    Ax = 0.1 * np.cos(2 * np.pi * grid.Y / grid.Ly)
    Ay = 0.2 + 0.05 * np.sin(2 * np.pi * grid.X / grid.Lx)
    lhs = T(apply_hamiltonian(-T(packet), grid, V, Ax, Ay))
    rhs = apply_hamiltonian(packet, grid, V, -Ax, -Ay)
    assert np.max(np.abs(lhs - rhs)) < 1e-10


def test_upper_cone_packet_goes_to_upper_cone_with_reversed_velocity(grid, packet):
    out = T(packet)
    up, low = band_weights(out, grid)
    assert low < 1e-10 * up
    v, v_out = np.array(expected_velocity(packet, grid)), np.array(expected_velocity(out, grid))
    assert np.max(np.abs(v_out + v)) < 1e-10
