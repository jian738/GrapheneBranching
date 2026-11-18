"""Small 2×2-field helpers shared by several test files (one source of truth; not part of the solver).

Arrays of 2×2 matrices have shape (2, 2, ...): element [a, b] at each point.
"""
import numpy as np


def matmul2(A, B):
    """Pointwise matrix product of two (2, 2, ...) arrays."""
    return np.einsum("ab...,bc...->ac...", A, B)


def dagger2(U):
    """Pointwise conjugate transpose of a (2, 2, ...) array."""
    return np.conj(np.swapaxes(U, 0, 1))


def identity2(shape):
    """(2, 2, *shape) array of identity matrices."""
    eye = np.zeros((2, 2) + tuple(shape), dtype=np.complex128)
    eye[0, 0] = 1.0
    eye[1, 1] = 1.0
    return eye


def placeholder_identity_kinetic(kx, ky, dt):
    """Plumbing placeholder, NOT a kinetic step: returns the identity at every k.
    With it, one Strang step reduces to P(dt/2)·P(dt/2) = P(dt), which tests the step composition."""
    return identity2(np.shape(kx))


def placeholder_translation_kinetic(kx, ky, dt):
    """Plumbing placeholder, NOT the Dirac kinetic step: the scalar phase e^{−i dt kx}·𝟙, i.e. a rigid
    shift by +dt along x. Tests that the stepper applies k-space matrices on the right axes."""
    U = identity2(np.shape(kx))
    return U * np.exp(-1j * dt * np.asarray(kx))
