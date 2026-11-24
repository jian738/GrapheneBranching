"""Scalar fields on the grid: the correlated random potential, its spatial taper, the absorbing layer,
and a smooth test bump. All return real float64 arrays."""
from __future__ import annotations

import numpy as np

from .grid import Grid, fft2, ifft2


def gaussian_bump(g: Grid, x0: float, y0: float, width: float, height: float) -> np.ndarray:
    """V(x, y) = height · exp(−((x−x0)² + (y−y0)²) / (2 width²)). Out: real float64 (ny, nx)."""
    if not width > 0:
        raise ValueError(f"width must be positive, got {width}")
    r2 = (g.X - x0) ** 2 + (g.Y - y0) ** 2
    return height * np.exp(-r2 / (2.0 * width**2))


def gaussian_random_potential(g: Grid, xi: float, v_rms: float, seed: int) -> np.ndarray:
    """Smooth random potential with ⟨V(r)V(0)⟩ = v_rms² exp(−r²/2ξ²), from white noise filtered in k-space.

    In:  grid, correlation length xi (code units), target rms v_rms, integer seed.
    Out: real float64 (ny, nx), periodic, with mean exactly 0 and rms exactly v_rms (each realization is
         rescaled, because ε = V_rms/E is the x-variable of the onset fit).
    The same seed always gives the same field (numpy default_rng; numpy version pinned). Scaling v_rms only
    rescales the field, so one seed gives the same landscape at every ε (common random numbers).
    """
    if not xi > 0:
        raise ValueError(f"xi must be positive, got {xi}")
    if v_rms < 0:
        raise ValueError(f"v_rms must be >= 0, got {v_rms}")
    white = np.random.default_rng(seed).standard_normal(g.shape)
    # Amplitude filter exp(−k²ξ²/4) → power spectrum exp(−k²ξ²/2) → correlation ∝ exp(−r²/2ξ²).
    k2 = g.KX**2 + g.KY**2
    field = ifft2(fft2(white) * np.exp(-k2 * xi**2 / 4.0))
    # The filter is even in k and the odd grid pairs every k with −k exactly, so the result is real
    # up to round-off; a large imaginary part would mean a broken k-grid.
    if np.max(np.abs(field.imag)) > 1e-10 * np.max(np.abs(field.real)):
        raise RuntimeError("filtered noise is not real; check the k-grid")
    V = field.real
    V = V - V.mean()
    return V * (v_rms / np.sqrt(np.mean(V**2)))


def smooth_window_x(g: Grid, x_on: float, x_off: float, ramp: float) -> np.ndarray:
    """Profile in x that is 0 before x_on, rises to 1 over `ramp` (raised cosine), stays 1, and falls back to 0
    over `ramp` ending at x_off. Out: float64 (nx,), broadcastable against (ny, nx).

    Used to switch disorder off in the launch region and the absorbing layers, so the initial state is a clean
    free state and the onset distance has a defined origin (x_on).
    """
    if not (ramp > 0 and x_on + 2 * ramp <= x_off):
        raise ValueError(f"need ramp > 0 and x_on + 2·ramp <= x_off, got {x_on}, {x_off}, {ramp}")
    x = g.x
    up = np.clip((x - x_on) / ramp, 0.0, 1.0)
    down = np.clip((x_off - x) / ramp, 0.0, 1.0)
    return 0.5 * (1 - np.cos(np.pi * up)) * 0.5 * (1 - np.cos(np.pi * down))


def absorbing_layer(g: Grid, width: float, strength: float) -> np.ndarray:
    """Absorber W(x) ≥ 0 at both x-ends: W = strength·((width − d)/width)² for distance d < width from an edge.

    Out: float64 (ny, nx); zero in the interior. Enters the position step as e^{−Wτ}.
    The quadratic ramp is gentle on the scale of a wavelength, which keeps reflection small. Because x is
    periodic, the left and right layers are adjacent across the boundary and act as one layer of width 2·width.
    """
    if not (width > 0 and strength >= 0 and 2 * width < g.Lx):
        raise ValueError(f"need 0 < width < Lx/2 and strength >= 0, got {width}, {strength}")
    d = np.minimum(g.x - g.x[0], g.x[0] + g.Lx - g.x)  # distance to the nearest x-edge of the periodic box
    w = strength * np.clip((width - d) / width, 0.0, None) ** 2
    return np.broadcast_to(w, g.shape).copy()
