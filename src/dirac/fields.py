"""Real magnetic field confined to a strip, as a vector potential that works on the periodic y-grid and the x-FFT.

Landau gauge: Ax = 0 and Ay = Ay(x) = ∫ B dx, so B = ∂x Ay. Units ħ = e = v_F = 1: the cyclotron radius is R_c = k0/B and
the dimensionless strength is β = B w / k0 = w / R_c for a strip of width w.
Ay is 0 before the strip and B·w after it (constant A outside the strip, CLAUDE.md). The x-FFT needs Ay periodic, so Ay is
smoothly returned to 0 in the right absorbing layer, where ψ is guarded to be ~0. That return implies a spurious opposite
flux there, harmless only while the state has no weight in it (the AbsorberGuard checks this).
"""
from __future__ import annotations

import numpy as np
from scipy import constants

from .grid import Grid, fft2, ifft2

LN2 = np.log(2.0)


def strip_profile(x, x1: float, x2: float, edge: float) -> np.ndarray:
    """Smooth top-hat B(x)/B0 = ½[tanh((x − x1)/edge) − tanh((x − x2)/edge)]: 1 inside [x1, x2], 0 outside."""
    x = np.asarray(x, dtype=float)
    return 0.5 * (np.tanh((x - x1) / edge) - np.tanh((x - x2) / edge))


def _ln_cosh(u):
    """ln cosh u without overflow for large |u|."""
    return np.logaddexp(u, -u) - LN2


def strip_vector_potential(g: Grid, b: float, x1: float, x2: float, edge: float, x_reset: float,
                           reset_w: float) -> tuple[np.ndarray, np.ndarray]:
    """(Ax, Ay), each (ny, nx), for B = b·strip_profile(x, x1, x2, edge), returned to zero around x_reset.

    Ay(x) = b·∫₋∞ˣ profile = b·[½ edge (ln cosh((x − x1)/edge) − ln cosh((x − x2)/edge)) + (x2 − x1)/2], exact.
    The reset multiplies Ay by ½[1 − tanh((x − x_reset)/reset_w)]. Ax = 0 everywhere.
    """
    x = g.x
    ay_x = b * (0.5 * edge * (_ln_cosh((x - x1) / edge) - _ln_cosh((x - x2) / edge)) + 0.5 * (x2 - x1))
    ay_x = ay_x * 0.5 * (1.0 - np.tanh((x - x_reset) / reset_w))
    Ay = np.broadcast_to(ay_x, g.shape).copy()
    return np.zeros(g.shape), Ay


def curl_z(Ax: np.ndarray, Ay: np.ndarray, g: Grid) -> np.ndarray:
    """B = ∂x Ay − ∂y Ax by spectral derivatives (valid because the fields are periodic). Test helper."""
    return np.real(ifft2(1j * g.KX * fft2(Ay) - 1j * g.KY * fft2(Ax)))


def beta_to_b(beta: float, width: float, k0: float = 1.0) -> float:
    """B (code units) for β = B w / k0, given the strip width w (code units)."""
    return beta * k0 / width


def b_code_to_tesla(b: float, density_cm2: float) -> float:
    """Physical field in tesla for a code-unit field b, for graphene at carrier density n (cm⁻²).

    Assumes the four-fold degenerate Fermi wavevector k0 = √(π n), which fixes the length unit 1/k0. Then
    B[T] = b · (ħ/e) · k0², and the magnetic length ℓ_B = 1/√b (code) equals 25.66 nm/√B[T].
    """
    k0 = np.sqrt(np.pi * density_cm2 * 1e4)  # m⁻¹
    return float(b * constants.hbar / constants.e * k0**2)
