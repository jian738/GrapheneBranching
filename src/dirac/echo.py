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
from .states import directional_part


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

    direction = +1 or −1 counts only the part of the state moving in +x or −x inside the region (None counts everything).
    Why: with no absorber the box is periodic, and backscatter leaving through the left edge wraps into the right-edge
    region moving LEFT (measured 1e-10 of the norm by step 1000, with the front 40 λ away). That weight is harmless; the
    front, which moves right, is what the guard must catch. run_echo_multi flips the direction for the return legs,
    because the time reverse of "right-movers arriving at the edge" is "left-movers arriving at the edge".
    """

    def __init__(self, W: np.ndarray, g: Grid, tol: float = 1e-12, direction: int | None = None):
        if direction not in (None, 1, -1):
            raise ValueError(f"direction must be None, +1 or -1, got {direction}")
        self.direction = direction
        self.W = np.asarray(W, dtype=float)
        self.grid = g
        self.tol = float(tol)
        self.max_weight = 0.0

    def check(self, psi: np.ndarray, where: str, strict: bool = True) -> None:
        """Record the region weight; raise AbsorberContactError above tol unless strict is False (record only)."""
        part = psi if self.direction is None else directional_part(psi, self.grid, self.direction)
        w = absorber_weight(part, self.W, self.grid)
        self.max_weight = max(self.max_weight, w)
        if strict and w > self.tol:
            raise AbsorberContactError(f"{where}: weight {w:.3e} inside the absorbing layer exceeds tol {self.tol:.0e}")

    def __call__(self, psi: np.ndarray, step: int) -> None:
        self.check(psi, f"step {step}")


def leading_edge(psi: np.ndarray, g: Grid, frac: float = 0.99) -> float:
    """x below which a fraction `frac` of the weight lies, from the x-marginal of |psi|² (weighted quantile).

    In: psi (..., 2, ny, nx); frac in (0, 1). Out: x in code units, accurate to one grid step.
    Why a high quantile and not the centroid: a front that splits (strip reflection) must still be seen when only a small
    part of it moves on; why not 1: weight of order 1e-8 wrapped around the periodic box must not count as "the front".
    """
    if not 0.0 < frac < 1.0:
        raise ValueError(f"frac must be in (0, 1), got {frac}")
    check_state(psi, g)
    p = np.sum(np.abs(psi) ** 2, axis=tuple(range(psi.ndim - 1)))  # marginal over components and y, shape (nx,)
    cum = np.cumsum(p)
    return float(g.x[min(int(np.searchsorted(cum, frac * cum[-1])), g.nx - 1)])


class FrontGuard(AbsorberGuard):
    """Guard on where the FRONT is, not on how much weight sits in the right-edge region.

    Raises AbsorberContactError when leading_edge(psi, frac) >= x_limit. It still records the weight in the region
    (max_weight, as AbsorberGuard) and the furthest leading edge seen (max_edge), but never raises on weight.
    Why (2026-11-25): with no absorber the box is periodic and the strip reflects part of the front, so weight of 1e-8
    (β = 0.2) or more wraps into the region long before the front gets there; every weight tolerance chosen from a few seeds
    failed on the next case. The thing the guard protects against, the front reaching the region where Ay is reset, is a
    position, so the guard tests a position. tol is not used.
    """

    def __init__(self, W: np.ndarray, g: Grid, x_limit: float, frac: float = 0.99):
        super().__init__(W, g, tol=float("inf"))
        self.x_limit = float(x_limit)
        self.frac = float(frac)
        self.max_edge = -float("inf")

    def check(self, psi: np.ndarray, where: str, strict: bool = True) -> None:
        """Record region weight and leading edge; raise if the edge is at or past x_limit (unless strict is False)."""
        self.max_weight = max(self.max_weight, absorber_weight(psi, self.W, self.grid))
        edge = leading_edge(psi, self.grid, self.frac)
        self.max_edge = max(self.max_edge, edge)
        if strict and edge >= self.x_limit:
            raise AbsorberContactError(f"{where}: the leading edge ({self.frac:.0%} of the weight) is at x = {edge:.1f}, "
                                       f"past the limit {self.x_limit:.1f}: the front reached the right-edge region")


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


def run_echo_multi(psi0: np.ndarray, forward, backward_steppers: dict, reversal, n_steps: int,
                   guard: AbsorberGuard | None = None, unguarded: tuple = ()) -> dict:
    """One forward leg, one reversal, then each backward stepper from the same reversed state.

    In:  psi0 (..., 2, ny, nx) complex128 (copied: the caller's array is never modified);
         forward: stepper with .step, .dt, .grid; backward_steppers: {name: stepper}, each with the same grid and dt
         as `forward` (their fields may differ, e.g. kept versus flipped B); reversal: function state → NEW state
         (single_valley_reversal); n_steps per leg; guard: optional AbsorberGuard, checked at the start, after the
         reversal and after every step of every leg.
    Out: {name: EchoResult}. Never renormalizes. Raises ValueError for a dt or grid mismatch between the legs.
    unguarded: names of return legs where the guard only RECORDS the region weight and never raises. Why: with the field
    kept (wrong sign on the return), part of the front reflects off the strip and reaches the right-edge region by itself
    (6.7e-6 at β = 0.003, measured 2026-11-25); that is physics, not a bug, and a tolerance cannot tell the two apart.
    The forward and the exact (flipped) legs stay strict.
    Sharing the forward leg halves the cost of a kept-versus-flipped comparison and removes any chance that the two
    returns start from different states. Each result's max_absorber_weight covers the forward leg and that return only.
    """
    g = forward.grid
    for name, back in backward_steppers.items():
        if back.dt != forward.dt:
            raise ValueError(f"forward dt {forward.dt} != dt {back.dt} of '{name}': the legs must use the same step")
        if back.grid.shape != g.shape:
            raise ValueError(f"forward and '{name}' use different grids")
    check_state(psi0, g)
    start = psi0.copy()
    target = reversal(start.copy())  # a copy, so a reversal that works in place cannot corrupt the target
    observers = ()
    if guard is not None:
        guard.check(start, "initial state")
        observers = (lambda p, k: guard.check(p, f"forward step {k}"),)
    psi1 = propagate(start, forward, n_steps, observers)
    psi2 = reversal(psi1.copy())
    forward_max = None
    if guard is not None:
        guard.check(psi2, "after reversal")
        forward_max = guard.max_weight
    results = {}
    forward_direction = None if guard is None else guard.direction
    if guard is not None and forward_direction is not None:
        guard.direction = -forward_direction  # the reversed front moves the other way (see AbsorberGuard)
    for name, back in backward_steppers.items():
        observers = ()
        if guard is not None:
            guard.max_weight = forward_max
            observers = (lambda p, k, name=name: guard.check(p, f"backward step {k} ({name})", strict=name not in unguarded),)
        psi3 = propagate(psi2.copy(), back, n_steps, observers)
        F = fidelity(target, psi3, g)
        results[name] = EchoResult(F=F, one_minus_F=1.0 - F, norm_forward=norm2(psi1, g), norm_final=norm2(psi3, g),
                                   max_absorber_weight=float("nan") if guard is None else guard.max_weight,
                                   dt=float(forward.dt), n_steps=int(n_steps))
    if guard is not None:
        guard.direction = forward_direction  # leave the caller's guard as it was given
    return results


def run_echo(psi0: np.ndarray, forward, backward, reversal, n_steps: int,
             guard: AbsorberGuard | None = None) -> EchoResult:
    """Forward leg, reversal, backward leg, fidelity against the reversed start state (see run_echo_multi)."""
    return run_echo_multi(psi0, forward, {"echo": backward}, reversal, n_steps, guard)["echo"]
