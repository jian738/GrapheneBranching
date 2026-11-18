"""★ Tests for the hand-written kinetic_step (derivation A5).
They fail with NotImplementedError until kinetic_step is filled in. scipy's expm is the independent reference."""
import numpy as np
from scipy.linalg import expm

from dirac.propagate import PAULI, kinetic_step
from dirac.states import upper_cone_spinor
from helpers import dagger2, identity2, matmul2

SX, SY = PAULI["x"], PAULI["y"]


def test_shape_and_dtype(grid):
    U = kinetic_step(grid.KX, grid.KY, 0.2)
    assert U.shape == (2, 2) + grid.shape
    assert U.dtype == np.complex128


def test_matches_expm_at_random_k(rng):
    kx, ky = rng.uniform(-4, 4, (2, 50))
    dts = rng.uniform(-0.5, 0.5, 50)
    for i in range(50):
        U = kinetic_step(np.array([kx[i]]), np.array([ky[i]]), dts[i])[:, :, 0]
        ref = expm(-1j * dts[i] * (kx[i] * SX + ky[i] * SY))
        assert np.max(np.abs(U - ref)) < 1e-12, f"mismatch at k=({kx[i]:.3f}, {ky[i]:.3f}), dt={dts[i]:.3f}"


def test_unitary_on_the_whole_grid(grid):
    U = kinetic_step(grid.KX, grid.KY, 0.2)
    assert np.max(np.abs(matmul2(dagger2(U), U) - identity2(grid.shape))) < 1e-13


def test_k_zero_is_identity_without_nan():
    """|k| = 0 is a removable 0/0; RuntimeWarnings are errors in this test suite (pyproject.toml)."""
    U = kinetic_step(np.zeros(1), np.zeros(1), 0.3)[:, :, 0]
    assert np.all(np.isfinite(U))
    assert np.max(np.abs(U - np.eye(2))) < 1e-15


def test_negative_dt_is_the_inverse(grid):
    U = kinetic_step(grid.KX, grid.KY, 0.2)
    U_back = kinetic_step(grid.KX, grid.KY, -0.2)
    assert np.max(np.abs(matmul2(U_back, U) - identity2(grid.shape))) < 1e-13


def test_group_law(grid):
    lhs = matmul2(kinetic_step(grid.KX, grid.KY, 0.13), kinetic_step(grid.KX, grid.KY, 0.07))
    assert np.max(np.abs(lhs - kinetic_step(grid.KX, grid.KY, 0.2))) < 1e-13


def test_upper_cone_spinor_gets_energy_phase(grid):
    dt = 0.2
    U = kinetic_step(grid.KX, grid.KY, dt)
    u = upper_cone_spinor(grid.KX, grid.KY)
    Uu = np.einsum("ab...,b...->a...", U, u)
    assert np.max(np.abs(Uu - np.exp(-1j * np.hypot(grid.KX, grid.KY) * dt) * u)) < 1e-13
