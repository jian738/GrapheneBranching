"""Tests of the solver parts written by the assistant: position step, step composition, observers, and Hψ.
None of these need kinetic_step; the stepper plumbing uses labelled placeholders from helpers.py."""
import numpy as np
import pytest
from scipy.linalg import expm

from dirac.grid import fft2, inner, norm2
from dirac.propagate import (PAULI, StrangStepper, apply_2x2, apply_hamiltonian, position_matrices,
                             propagate)
from dirac.states import centroid, expected_velocity, upper_cone_spinor
from helpers import dagger2, identity2, matmul2, placeholder_identity_kinetic, placeholder_translation_kinetic

SX, SY = PAULI["x"], PAULI["y"]


# --- position step -------------------------------------------------------------------------------------------

def test_position_matrices_match_expm(rng):
    V, Ax, Ay = rng.uniform(-1, 1, (3, 4, 5))
    tau = 0.37
    U = position_matrices(V, Ax, Ay, 0.0, tau)
    assert U.shape == (2, 2, 4, 5) and U.dtype == np.complex128
    for i in range(4):
        for j in range(5):
            h = V[i, j] * PAULI["0"] - Ax[i, j] * SX - Ay[i, j] * SY
            assert np.max(np.abs(U[:, :, i, j] - expm(-1j * tau * h))) < 1e-13


def test_position_matrices_unitary_and_inverted_by_negative_tau(rng):
    V, Ax, Ay = rng.uniform(-2, 2, (3, 6, 7))
    U = position_matrices(V, Ax, Ay, 0.0, 0.25)
    assert np.max(np.abs(matmul2(dagger2(U), U) - identity2((6, 7)))) < 1e-13
    assert np.max(np.abs(matmul2(position_matrices(V, Ax, Ay, 0.0, -0.25), U) - identity2((6, 7)))) < 1e-13


def test_zero_vector_potential_gives_scalar_phase(rng):
    V = rng.uniform(-1, 1, (3, 4))
    U = position_matrices(V, 0.0, 0.0, 0.0, 0.3)
    assert np.max(np.abs(U - identity2((3, 4)) * np.exp(-1j * 0.3 * V))) < 1e-14


def test_absorber_multiplies_by_exact_damping_factor(rng):
    V, Ax, Ay = rng.uniform(-1, 1, (3, 4, 4))
    W = rng.uniform(0, 2, (4, 4))
    U0 = position_matrices(V, Ax, Ay, 0.0, 0.1)
    UW = position_matrices(V, Ax, Ay, W, 0.1)
    assert np.max(np.abs(UW - U0 * np.exp(-0.1 * W))) < 1e-15


def test_position_matrices_reject_complex_fields_and_gain():
    with pytest.raises(TypeError):
        position_matrices(np.array([1.0 + 1e-17j]), 0.0, 0.0, 0.0, 0.1)
    with pytest.raises(ValueError):
        position_matrices(0.0, 0.0, 0.0, np.array([-1e-3]), 0.1)


def test_apply_2x2_matches_einsum(rng):
    U = rng.normal(size=(2, 2, 3, 4)) + 1j * rng.normal(size=(2, 2, 3, 4))
    psi = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
    out = apply_2x2(U, psi)
    assert np.max(np.abs(out - np.einsum("abyx,byx->ayx", U, psi))) < 1e-14
    with pytest.raises(ValueError):
        apply_2x2(U, psi[:1])


# --- stepper plumbing (placeholders, not the kinetic step) ---------------------------------------------------

def test_step_composes_two_half_position_steps(grid, packet, bump, rng):
    """With an identity 'kinetic' matrix, P(dt/2)·P(dt/2) must equal P(dt): checks order and the FFT round trip."""
    Ax, Ay = 0.1 * bump, -0.2 * bump
    W = np.zeros(grid.shape)
    stepper = StrangStepper(grid, bump, Ax, Ay, W, 0.2, kinetic=placeholder_identity_kinetic)
    expected = apply_2x2(position_matrices(bump, Ax, Ay, W, 0.2), packet)
    assert np.max(np.abs(stepper.step(packet) - expected)) < 1e-13


def test_kinetic_matrices_act_on_the_x_axis(grid, packet):
    """A scalar e^{-i dt kx} must shift the packet by +dt in x and not at all in y (catches KX/KY mix-ups)."""
    stepper = StrangStepper(grid, 0.0, 0.0, 0.0, 0.0, 0.2, kinetic=placeholder_translation_kinetic)
    x0, y0 = centroid(packet, grid)
    x1, y1 = centroid(propagate(packet, stepper, 10), grid)
    assert abs((x1 - x0) - 2.0) < 1e-10 and abs(y1 - y0) < 1e-10


def test_stepper_rejects_bad_kinetic_output(grid):
    def low_precision(kx, ky, dt):
        return placeholder_identity_kinetic(kx, ky, dt).astype(np.complex64)

    def wrong_shape(kx, ky, dt):
        return placeholder_identity_kinetic(kx, ky, dt)[:, :, :5]

    def nan_at_k0(kx, ky, dt):
        U = placeholder_identity_kinetic(kx, ky, dt)
        U[0, 0, 0, 0] = np.nan
        return U

    with pytest.raises(TypeError):
        StrangStepper(grid, 0.0, 0.0, 0.0, 0.0, 0.2, kinetic=low_precision)
    with pytest.raises(ValueError):
        StrangStepper(grid, 0.0, 0.0, 0.0, 0.0, 0.2, kinetic=wrong_shape)
    with pytest.raises(ValueError, match="NaN"):
        StrangStepper(grid, 0.0, 0.0, 0.0, 0.0, 0.2, kinetic=nan_at_k0)


def test_stepper_does_not_mutate_input_and_freezes_fields(grid, packet, bump):
    stepper = StrangStepper(grid, bump, 0.0, 0.1, 0.0, 0.2, kinetic=placeholder_identity_kinetic)
    before = packet.copy()
    stepper.step(packet)
    assert np.array_equal(packet, before)
    with pytest.raises(ValueError):
        stepper.V[0, 0] = 1.0
    with pytest.raises(TypeError):
        StrangStepper(grid, bump + 0j, 0.0, 0.0, 0.0, 0.2, kinetic=placeholder_identity_kinetic)
    with pytest.raises(TypeError):
        stepper.step(packet.astype(np.complex64))


def test_propagate_calls_observers_after_every_step(grid, packet):
    stepper = StrangStepper(grid, 0.0, 0.0, 0.0, 0.0, 0.2, kinetic=placeholder_identity_kinetic)
    seen = []
    out = propagate(packet, stepper, 4, observers=[lambda psi, k: seen.append((k, norm2(psi, grid)))])
    assert [k for k, _ in seen] == [1, 2, 3, 4]
    assert np.max(np.abs(out - packet)) < 1e-13
    assert propagate(packet, stepper, 0) is packet
    with pytest.raises(ValueError):
        propagate(packet, stepper, -1)


# --- Hamiltonian application (generator, used by later symmetry tests) ----------------------------------------

def _plane_wave(grid, ix, iy, spinor):
    phase = np.exp(1j * (grid.kx[ix] * grid.X + grid.ky[iy] * grid.Y))
    return (spinor[:, None, None] * phase).astype(np.complex128)


def test_hamiltonian_plane_wave_eigenvalues(grid):
    """On grid plane waves Hψ is exact: |k| on the upper cone, |k − A| with constant A, plus V."""
    ix, iy = 9, -4
    kx, ky = grid.kx[ix], grid.ky[iy]
    psi = _plane_wave(grid, ix, iy, upper_cone_spinor(kx, ky))
    assert np.max(np.abs(apply_hamiltonian(psi, grid, 0.0, 0.0, 0.0) - np.hypot(kx, ky) * psi)) < 1e-12
    A = (0.13, -0.07)
    psi_A = _plane_wave(grid, ix, iy, upper_cone_spinor(kx - A[0], ky - A[1]))
    expected = (np.hypot(kx - A[0], ky - A[1]) + 0.05) * psi_A
    assert np.max(np.abs(apply_hamiltonian(psi_A, grid, 0.05, A[0], A[1]) - expected)) < 1e-12


def test_hamiltonian_is_hermitian(grid, rng, bump):
    def smooth_state():
        c = rng.normal(size=(2,) + grid.shape) + 1j * rng.normal(size=(2,) + grid.shape)
        return np.fft.ifft2(c * np.exp(-(grid.KX**2 + grid.KY**2)))

    phi, psi = smooth_state(), smooth_state()
    V, Ax, Ay = bump, 0.3 * bump, -0.5 * bump
    lhs = inner(phi, apply_hamiltonian(psi, grid, V, Ax, Ay), grid)
    rhs = inner(apply_hamiltonian(phi, grid, V, Ax, Ay), psi, grid)
    assert abs(lhs - rhs) < 1e-12 * abs(lhs)


def test_velocity_identity_for_tilted_packet(grid, packet):
    """d<x>/dt = 2 Im<xψ|Hψ> equals the cone velocity <k_hat> on the grid: validates the centroid-velocity test
    before any propagation (the periodic grid and Gaussian tails could have broken it)."""
    Hpsi = apply_hamiltonian(packet, grid, 0.0, 0.0, 0.0)
    vx = 2 * inner(grid.X * packet, Hpsi, grid).imag
    vy = 2 * inner(grid.Y * packet, Hpsi, grid).imag
    ex, ey = expected_velocity(packet, grid)
    assert abs(vx - ex) < 1e-10 and abs(vy - ey) < 1e-10
