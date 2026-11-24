"""Symmetric (Strang) split-operator stepping for H = σ·(p − A) + V − iW  (valley K, ħ = v_F = 1).

One step:  S(dt) = P(dt/2) · K(dt) · P(dt/2), with
    P(τ)  = e^{−Wτ} · exp(−iτ [V𝟙 − Ax σx − Ay σy])     pointwise 2×2 in real space
    K(dt) = F⁻¹ · exp(−i dt σ·k) · F                      pointwise 2×2 in k space (kinetic_step, written by hand)
W ≥ 0 is the absorbing layer (zero inside the physical region).
"""
from __future__ import annotations

import numpy as np

from .grid import Grid, check_state, fft2, ifft2


def _pauli(entries) -> np.ndarray:
    m = np.array(entries, dtype=np.complex128)
    m.flags.writeable = False
    return m


PAULI = {
    "0": _pauli([[1, 0], [0, 1]]),
    "x": _pauli([[0, 1], [1, 0]]),
    "y": _pauli([[0, -1j], [1j, 0]]),
    "z": _pauli([[1, 0], [0, -1]]),
}


def kinetic_step(kx, ky, dt):
    """Exact free Dirac propagator for one time step, one 2×2 matrix per k-point.
    *** STUB: written by hand (derivation task A5). ***

    Implements  U(k) = exp(−i dt σ·k),  σ·k = kx σx + ky σy  (valley K, ħ = v_F = 1).

    Parameters
    ----------
    kx, ky : real ndarrays of the same shape (normally Grid.KX, Grid.KY).
    dt : float; may be negative (the reversibility tests run S(−dt)).

    Returns
    -------
    U : complex128 ndarray of shape (2, 2, *kx.shape); U[a, b] is the (a, b) matrix element at each k.

    Requirements (pinned by tests/test_kinetic_stub.py):
    - exactly unitary in complex128 (U†U = 𝟙 to ~1e-13);
    - equals scipy.linalg.expm(-1j*dt*(kx*σx + ky*σy)) at random k (1e-12);
    - |k| = 0 gives the identity, with no NaN and no RuntimeWarning (pytest treats RuntimeWarnings as errors);
    - U(dt)·U(−dt) = 𝟙 and U(a)·U(b) = U(a + b);
    - the upper-cone spinor states.upper_cone_spinor(kx, ky) picks up the phase exp(−i|k|dt).
    Use your closed form from A5. Do not call expm/eigh here: the tests use expm as the independent check.
    """
    k = np.hypot(kx, ky)
    c = np.cos(k * dt)
    # s = sin(|k| dt)/|k|. np.sinc(x) = sin(πx)/(πx) is 1 at x = 0, so the k = 0 point needs no division.
    s = dt * np.sinc(k * dt / np.pi)
    U = np.empty((2, 2) + kx.shape, dtype=np.complex128)
    U[0, 0] = c
    U[1, 1] = c
    U[0, 1] = -1j * s * (kx - 1j * ky)
    U[1, 0] = -1j * s * (kx + 1j * ky)
    return U


def position_matrices(V, Ax, Ay, W, tau) -> np.ndarray:
    """Position-step propagator P(τ) = e^{−Wτ} · exp(−iτ [V𝟙 − Ax σx − Ay σy]) at every grid point.

    In:  V, Ax, Ay, W real arrays (or scalars) broadcastable to one shape S; W ≥ 0; tau may be negative.
    Out: complex128 array (2, 2, *S); element [a, b] is the (a, b) matrix entry at each point.
    Method: batched numpy.linalg.eigh of the 2×2 Hermitian matrix, U = Q e^{−iτΛ} Q†. Generic on purpose: it does
    not use the Pauli closed form (that is task A5), and it would handle extra 2×2 terms (e.g. a mass σz) unchanged.
    Raises TypeError for complex fields (an imaginary part breaks hermiticity and time-reversal symmetry) and
    ValueError for W < 0 (that would be gain, not absorption).
    """
    fields = [np.asarray(f) for f in (V, Ax, Ay, W)]
    for name, f in zip(("V", "Ax", "Ay", "W"), fields):
        if np.iscomplexobj(f):
            raise TypeError(f"{name} must be real")
    V, Ax, Ay, W = np.broadcast_arrays(*(f.astype(np.float64) for f in fields))
    if np.any(W < 0):
        raise ValueError("W must be >= 0 (absorption); W < 0 would be gain")
    h = np.zeros(V.shape + (2, 2), dtype=np.complex128)
    h[..., 0, 0] = V
    h[..., 1, 1] = V
    h[..., 0, 1] = -(Ax - 1j * Ay)  # −(Ax σx + Ay σy), upper-right entry
    h[..., 1, 0] = -(Ax + 1j * Ay)
    evals, Q = np.linalg.eigh(h)
    U = (Q * np.exp(-1j * tau * evals)[..., None, :]) @ np.conj(np.swapaxes(Q, -1, -2))
    U *= np.exp(-W * tau)[..., None, None]
    return np.ascontiguousarray(np.moveaxis(U, (-2, -1), (0, 1)))


def apply_2x2(U: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Pointwise matrix–spinor product, out[a] = Σ_b U[a, b]·psi[b]. U (2, 2, ny, nx), psi (2, ny, nx).
    Returns a new array (psi is not modified)."""
    if psi.shape[0] != 2 or U.shape[:2] != (2, 2):
        raise ValueError(f"expected U (2, 2, ...) and psi (2, ...), got {U.shape} and {psi.shape}")
    return np.stack([U[0, 0] * psi[0] + U[0, 1] * psi[1], U[1, 0] * psi[0] + U[1, 1] * psi[1]])


def _frozen_field(F, g: Grid, name: str) -> np.ndarray:
    """Return a read-only float64 copy of F broadcast to the grid shape; TypeError if F is complex."""
    F = np.asarray(F)
    if np.iscomplexobj(F):
        raise TypeError(f"{name} must be real")
    F = np.array(np.broadcast_to(F.astype(np.float64), g.shape))
    F.flags.writeable = False
    return F


def _check_matrix_field(U, g: Grid, name: str) -> None:
    """Raise unless U is a finite complex128 array of shape (2, 2, ny, nx)."""
    if not isinstance(U, np.ndarray) or U.dtype != np.complex128:
        raise TypeError(f"{name} must return a complex128 ndarray, got {getattr(U, 'dtype', type(U))} "
                        "(lower precision would hide the 1e-10 norm and echo tests)")
    if U.shape != (2, 2) + g.shape:
        raise ValueError(f"{name} returned shape {U.shape}, expected {(2, 2) + g.shape}")
    if not np.all(np.isfinite(U)):
        raise ValueError(f"{name} returned NaN or inf (check the |k| = 0 point)")


class StrangStepper:
    """One symmetric split-operator step S(dt) = P(dt/2) K(dt) P(dt/2) for a static H = σ·(p − A) + V − iW.

    In:  g (Grid); V, Ax, Ay, W real, broadcastable to (ny, nx), W ≥ 0; dt (may be negative);
         kinetic: function (kx, ky, dt) -> (2, 2, ny, nx), default kinetic_step.
    The kinetic and position matrices are computed once here (H does not change in time). Each step() applies
    the whole palindrome: half-steps of consecutive steps are deliberately NOT fused, so every step is exactly
    time-symmetric on its own, which is what makes the echo exact (costs ~10% extra).
    The fields are stored read-only so a return leg cannot silently use a modified H.
    """

    def __init__(self, g: Grid, V, Ax, Ay, W, dt: float, kinetic=None):
        if kinetic is None:
            kinetic = kinetic_step  # looked up at call time, so the hand-written version is always used
        self.grid = g
        self.dt = float(dt)
        self.V = _frozen_field(V, g, "V")
        self.Ax = _frozen_field(Ax, g, "Ax")
        self.Ay = _frozen_field(Ay, g, "Ay")
        self.W = _frozen_field(W, g, "W")
        U_kin = kinetic(g.KX, g.KY, self.dt)
        _check_matrix_field(U_kin, g, "kinetic")
        self.U_kin = U_kin
        self.U_pos = position_matrices(self.V, self.Ax, self.Ay, self.W, self.dt / 2)

    def step(self, psi: np.ndarray) -> np.ndarray:
        """Return S(dt)·psi for a (2, ny, nx) complex128 state; psi itself is not modified."""
        check_state(psi, self.grid)
        half = apply_2x2(self.U_pos, psi)
        full = ifft2(apply_2x2(self.U_kin, fft2(half)))
        return apply_2x2(self.U_pos, full)


def propagate(psi: np.ndarray, stepper, n_steps: int, observers=()) -> np.ndarray:
    """Apply stepper.step n_steps times and return the final state; psi itself is not modified.

    After step k (k = 1..n_steps) every observer is called as obs(psi_k, k), e.g. to accumulate fluence or
    to check absorber contact. Never renormalizes: lost norm must stay visible (absorber contact or a bug).
    """
    if int(n_steps) != n_steps or n_steps < 0:
        raise ValueError(f"n_steps must be a non-negative integer, got {n_steps}")
    for k in range(1, int(n_steps) + 1):
        psi = stepper.step(psi)
        for observe in observers:
            observe(psi, k)
    return psi


def apply_hamiltonian(psi: np.ndarray, g: Grid, V, Ax, Ay) -> np.ndarray:
    """Return Hψ for H = σ·(p − A) + V (no absorber), with p = −i∇ applied spectrally.

    In:  psi (2, ny, nx) complex128; V, Ax, Ay real arrays (ny, nx) or scalars.
    Out: Hψ, same shape. This is the generator, not the propagator; it is used for the symmetry tests
    (Θ H Θ⁻¹ = H) and for the velocity identity d⟨x⟩/dt = 2 Im⟨xψ|Hψ⟩.
    """
    check_state(psi, g)
    V, Ax, Ay = (_frozen_field(f, g, n) for f, n in ((V, "V"), (Ax, "Ax"), (Ay, "Ay")))
    psik = fft2(psi)
    pi_x = ifft2(g.KX * psik) - Ax * psi  # Π_x ψ, both components
    pi_y = ifft2(g.KY * psik) - Ay * psi
    # σ·Π = [[0, Πx − iΠy], [Πx + iΠy, 0]]
    return np.stack([pi_x[1] - 1j * pi_y[1] + V * psi[0],
                     pi_x[0] + 1j * pi_y[0] + V * psi[1]])
