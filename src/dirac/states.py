"""Initial wavepackets and cone (band) projections for valley K, where the free Hamiltonian is σ·k.

Packets are built in k-space and projected onto the upper (positive-energy) cone at every k. That makes them
exactly periodic on the grid and exactly single-band, so "stays on the upper cone" and "moves at ⟨k̂⟩" have
exact known answers in the tests.
"""
from __future__ import annotations

import numpy as np

from .grid import Grid, check_state, fft2, ifft2, norm2

_INV_SQRT2 = 1.0 / np.sqrt(2.0)


def upper_cone_spinor(kx, ky) -> np.ndarray:
    """Positive-energy eigenvector of σ·k: (1, e^{iθ})/√2 with θ = atan2(ky, kx). Shape (2, *kx.shape).

    At k = 0 every spinor is an eigenvector; atan2 gives θ = 0 there (finite, no warning).
    """
    theta = np.asarray(np.arctan2(ky, kx))
    u = np.empty((2,) + theta.shape, dtype=np.complex128)
    u[0] = _INV_SQRT2
    u[1] = _INV_SQRT2 * np.exp(1j * theta)
    return u


def lower_cone_spinor(kx, ky) -> np.ndarray:
    """Negative-energy eigenvector of σ·k: (1, −e^{iθ})/√2. Shape (2, *kx.shape)."""
    theta = np.asarray(np.arctan2(ky, kx))
    u = np.empty((2,) + theta.shape, dtype=np.complex128)
    u[0] = _INV_SQRT2
    u[1] = -_INV_SQRT2 * np.exp(1j * theta)
    return u


def _cone_coefficients(psi: np.ndarray, g: Grid):
    """Return (u, l, c_up, c_low): cone spinors at each k and the projections of FFT(psi) onto them."""
    check_state(psi, g)
    if psi.ndim != 3:
        raise ValueError("cone projection is defined for single-valley states of shape (2, ny, nx)")
    psik = fft2(psi)
    u = upper_cone_spinor(g.KX, g.KY)
    l = lower_cone_spinor(g.KX, g.KY)
    c_up = np.conj(u[0]) * psik[0] + np.conj(u[1]) * psik[1]
    c_low = np.conj(l[0]) * psik[0] + np.conj(l[1]) * psik[1]
    return u, l, c_up, c_low


def band_projection(psi: np.ndarray, g: Grid):
    """Split psi into its upper- and lower-cone parts (psi_up + psi_low == psi). In/out shape (2, ny, nx)."""
    u, l, c_up, c_low = _cone_coefficients(psi, g)
    return ifft2(u * c_up), ifft2(l * c_low)


def band_weights(psi: np.ndarray, g: Grid):
    """Return (weight on the upper cone, weight on the lower cone); they sum to norm2(psi)."""
    _, _, c_up, c_low = _cone_coefficients(psi, g)
    scale = g.dA / (g.nx * g.ny)  # Parseval for the unnormalized forward FFT
    return float(np.sum(np.abs(c_up) ** 2) * scale), float(np.sum(np.abs(c_low) ** 2) * scale)


def _normalized(psi: np.ndarray, g: Grid) -> np.ndarray:
    """Return psi / ‖psi‖."""
    return psi / np.sqrt(norm2(psi, g))


def gaussian_front(g: Grid, x0: float, sigma_x: float, k0: float) -> np.ndarray:
    """y-uniform plane front on the upper cone, normalized: |psi|² ∝ exp(−(x−x0)²/2σx²), momentum k0 x̂.

    Built in k-space: only the ky = 0 row is filled, with amplitude exp(−(kx−k0)²σx²), so psi is exactly
    periodic and exactly y-independent. Out: complex128 (2, ny, nx).
    """
    kx = g.kx
    c = np.exp(-(((kx - k0) * sigma_x) ** 2)) * np.exp(-1j * kx * (x0 - g.x[0]))
    psik = np.zeros((2, g.ny, g.nx), dtype=np.complex128)
    psik[:, 0, :] = upper_cone_spinor(kx, np.zeros_like(kx)) * c  # row 0 is ky = 0 in FFT order
    return _normalized(ifft2(psik), g)


def gaussian_packet(g: Grid, x0: float, y0: float, sigma_x: float, sigma_y: float, k0: float,
                    theta0: float) -> np.ndarray:
    """2D Gaussian packet on the upper cone, normalized, with mean momentum k0·(cos θ0, sin θ0); theta0 in radians.

    (x0, y0) is the centre of the Gaussian *envelope*. The |psi|² centroid is shifted from it by the Berry
    connection of the spinor gauge used here, ⟨𝒜⟩ with 𝒜(k) = i⟨u|∇_k u⟩ = (ky, −kx)/(2|k|²): about
    (+0.25, −0.43)/k0 for θ0 = 30°. The y-uniform front has θ_k = 0 everywhere, so it has no shift.
    Out: complex128 (2, ny, nx).
    """
    kcx, kcy = k0 * np.cos(theta0), k0 * np.sin(theta0)
    c = np.exp(-(((g.KX - kcx) * sigma_x) ** 2) - ((g.KY - kcy) * sigma_y) ** 2)
    c = c * np.exp(-1j * (g.KX * (x0 - g.x[0]) + g.KY * (y0 - g.y[0])))
    return _normalized(ifft2(upper_cone_spinor(g.KX, g.KY) * c), g)


def directional_part(psi: np.ndarray, g: Grid, direction: int) -> np.ndarray:
    """The part of psi moving in +x (direction = +1) or −x (−1), as a real-space state of the same shape.

    Same rule as directional_weights: +x movers = upper cone with kx > 0 plus lower cone with kx < 0. Modes with kx = 0
    belong to neither part. Used by the echo guard to watch only the weight that is heading for the right edge.
    """
    if direction not in (1, -1):
        raise ValueError(f"direction must be +1 or -1, got {direction}")
    u, l, c_up, c_low = _cone_coefficients(psi, g)
    keep_up = (g.KX * direction) > 0
    return ifft2(u * (c_up * keep_up) + l * (c_low * ~keep_up * (g.KX != 0)))


def centroid(psi: np.ndarray, g: Grid):
    """Return (⟨x⟩, ⟨y⟩) weighted by |psi|² summed over components.

    A plain (not circular) mean: valid only while the packet is far from the periodic edges.
    """
    check_state(psi, g)
    w = np.sum(np.abs(psi) ** 2, axis=tuple(range(psi.ndim - 2)))
    total = w.sum()
    return float((w * g.X).sum() / total), float((w * g.Y).sum() / total)


def directional_weights(psi: np.ndarray, g: Grid):
    """Weights moving in +x and in −x: (w_right, w_left).

    Upper-cone parts move along +k̂ and lower-cone parts along −k̂, so right-moving = upper with kx > 0 plus lower
    with kx < 0. Modes with kx = 0 count in neither, so w_right + w_left ≤ norm2(psi). Used to separate
    reflected from transmitted weight (e.g. at an absorbing layer) without masking in real space.
    """
    _, _, c_up, c_low = _cone_coefficients(psi, g)
    scale = g.dA / (g.nx * g.ny)
    up, low = np.abs(c_up) ** 2, np.abs(c_low) ** 2
    right = np.sum(up[g.KX > 0]) + np.sum(low[g.KX < 0])
    left = np.sum(up[g.KX < 0]) + np.sum(low[g.KX > 0])
    return float(right * scale), float(left * scale)


def expected_velocity(psi: np.ndarray, g: Grid):
    """Zitterbewegung-free group velocity (v_F = 1): upper-cone parts move along +k̂, lower-cone parts along −k̂.

    Out: (vx, vy) = Σ_k (|c_up|² − |c_low|²) k̂ / Σ_k (|c_up|² + |c_low|²), with k̂ = 0 at k = 0.
    For a single-band state this is the exact centroid velocity.
    """
    _, _, c_up, c_low = _cone_coefficients(psi, g)
    kabs = np.hypot(g.KX, g.KY)
    khat_x = np.divide(g.KX, kabs, out=np.zeros_like(kabs), where=kabs > 0)
    khat_y = np.divide(g.KY, kabs, out=np.zeros_like(kabs), where=kabs > 0)
    w_signed = np.abs(c_up) ** 2 - np.abs(c_low) ** 2
    total = np.sum(np.abs(c_up) ** 2 + np.abs(c_low) ** 2)
    return float(np.sum(w_signed * khat_x) / total), float(np.sum(w_signed * khat_y) / total)
