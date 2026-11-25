"""Echo protocol and fidelity: forward leg, time reversal, backward leg, overlap with the reversed start state.

    ψ1 = S_fwd^n ψ0,   ψ2 = Θ ψ1,   ψ3 = S_back^n ψ2,   F = |⟨Θψ0 | ψ3⟩|².

Why the target is Θψ0 and not ψ0: the reversal flips the momentum, so after the backward leg the packet is back at its
start position but moving with −k (a state Θψ0). Comparing ψ3 with ψ0 would give F ≈ 0 even for perfect code. F as defined
here equals |⟨ψ0 | Θ⁻¹ψ3⟩|², the overlap with ψ0 after undoing Θ.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid, check_state, inner, norm2
from .propagate import propagate


class AbsorberContactError(RuntimeError):
    """The state has weight inside an absorbing layer: the echo is no longer reversible."""


def single_valley_reversal(psi: np.ndarray) -> np.ndarray:
    """Single-valley time reversal T_v = i σy K (written by hand, derivation task A4).

    Acts on a real-space state psi of shape (2, ny, nx), complex128: complex-conjugate each component IN REAL SPACE
    (K), then multiply the two components by the matrix iσy. It is antiunitary, T_v² = −1, and maps
    H(V, A) = σ·(p − A) + V to H(V, −A): V and σ·p are unchanged, the vector potential flips sign.

    Do NOT conjugate in k-space: K in k-space is ψ̂(k) → conj(ψ̂(−k)), not conj(ψ̂(k)).
    Return a NEW array; never modify the input (the echo keeps ψ0 as its target).
    Pinned by tests/test_reversal_stub.py and the echo tests in tests/test_echo.py.
    """
    out = np.empty_like(psi)
    out[0] = np.conj(psi[1])  # iσy = [[0, 1], [−1, 0]] applied to conj(psi), componentwise in real space
    out[1] = -np.conj(psi[0])
    return out


def fidelity(target: np.ndarray, psi: np.ndarray, g: Grid) -> float:
    """F = |⟨target|psi⟩|².

    Not divided by ‖psi‖² or ‖target‖²: norm lost to an absorber or a bug must show up as F < 1, not be hidden.
    In: two complex128 states of the same shape (..., 2, ny, nx). Out: float in [0, ‖target‖²‖psi‖²].
    """
    check_state(target, g)
    check_state(psi, g)
    return float(abs(inner(target, psi, g)) ** 2)


def absorber_weight(psi: np.ndarray, W: np.ndarray, g: Grid) -> float:
    """Probability inside the absorbing layer: Σ |psi|² dA over the grid points where W > 0."""
    check_state(psi, g)
    mask = np.asarray(W) > 0
    return float(np.sum(np.abs(psi[..., mask]) ** 2) * g.dA)


class AbsorberGuard:
    """Observer for propagate(): raises AbsorberContactError if the weight inside the layer exceeds tol.

    Why: the layer is non-Hermitian (e^{−Wτ}); reversing it would need gain. tol = 1e-12 sits below the 1e-10 echo
    tolerance, so contact cannot hide inside the echo's own error budget. max_weight keeps the largest weight seen.
    """

    def __init__(self, W: np.ndarray, g: Grid, tol: float = 1e-12):
        self.W = np.asarray(W, dtype=float)
        self.grid = g
        self.tol = float(tol)
        self.max_weight = 0.0

    def check(self, psi: np.ndarray, where: str) -> None:
        w = absorber_weight(psi, self.W, self.grid)
        self.max_weight = max(self.max_weight, w)
        if w > self.tol:
            raise AbsorberContactError(f"{where}: weight {w:.3e} inside the absorbing layer exceeds tol {self.tol:.0e}")

    def __call__(self, psi: np.ndarray, step: int) -> None:
        self.check(psi, f"step {step}")


@dataclass(frozen=True)
class EchoResult:
    """F, 1 − F (raw difference; can be −2e-16 from round-off), norms after the forward leg and at the end,
    the largest absorber weight seen (NaN without a guard), and the dt and steps per leg that were used."""
    F: float
    one_minus_F: float
    norm_forward: float
    norm_final: float
    max_absorber_weight: float
    dt: float
    n_steps: int


def run_echo(psi0: np.ndarray, forward, backward, reversal, n_steps: int,
             guard: AbsorberGuard | None = None) -> EchoResult:
    """Forward leg, reversal, backward leg, fidelity against the reversed start state.

    In:  psi0 (..., 2, ny, nx) complex128 (copied: the caller's array is never modified);
         forward, backward: steppers with .step, .dt, .grid (same grid, same dt; their fields may differ, e.g. kept
         versus flipped B); reversal: function state → NEW state (single_valley_reversal); n_steps per leg;
         guard: optional AbsorberGuard, checked at the start, after the reversal and after every step of both legs.
    Out: EchoResult. Never renormalizes. Raises ValueError for a dt or grid mismatch between the legs.
    """
    g = forward.grid
    if backward.dt != forward.dt:
        raise ValueError(f"forward dt {forward.dt} != backward dt {backward.dt}: the legs must use the same step")
    if backward.grid.shape != g.shape:
        raise ValueError("forward and backward steppers use different grids")
    check_state(psi0, g)
    start = psi0.copy()
    target = reversal(start.copy())  # a copy, so a reversal that works in place cannot corrupt the target
    observers = ()
    if guard is not None:
        guard.check(start, "initial state")
        observers = (lambda p, k: guard.check(p, f"forward step {k}"),)
    psi1 = propagate(start, forward, n_steps, observers)
    psi2 = reversal(psi1.copy())
    if guard is not None:
        guard.check(psi2, "after reversal")
        observers = (lambda p, k: guard.check(p, f"backward step {k}"),)
    psi3 = propagate(psi2, backward, n_steps, observers)
    F = fidelity(target, psi3, g)
    return EchoResult(F=F, one_minus_F=1.0 - F, norm_forward=norm2(psi1, g), norm_final=norm2(psi3, g),
                      max_absorber_weight=float("nan") if guard is None else guard.max_weight,
                      dt=float(forward.dt), n_steps=int(n_steps))
