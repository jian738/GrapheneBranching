"""Periodic real/k-space grid, FFT conventions, and inner products for spinor states.

A single-valley state is a complex128 array of shape (2, ny, nx): sublattice components (A, B) on the grid.
x (last axis) is the propagation direction. Both directions are periodic for the FFT; absorbing layers in x
enter later as a damping factor in the position step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft

# Use all cores. Each 1D transform is computed the same way whatever the thread count, so results match
# workers=1 bit for bit (checked in tests/test_grid.py) and runs stay reproducible.
FFT_WORKERS = -1


@dataclass(frozen=True, eq=False)
class Grid:
    """Square-cell periodic grid.

    nx, ny: number of points (both odd). dx: spacing in x and y (code units 1/k0).
    x (nx,), y (ny,): coordinates. kx (nx,), ky (ny,): wavenumbers in FFT order.
    X, Y, KX, KY: (ny, nx) meshes. All arrays are read-only.
    """

    nx: int
    ny: int
    dx: float
    x: np.ndarray
    y: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    KX: np.ndarray
    KY: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        """(ny, nx): the shape of one spinor component."""
        return (self.ny, self.nx)

    @property
    def dA(self) -> float:
        """Area element dx² used in inner products."""
        return self.dx * self.dx

    @property
    def Lx(self) -> float:
        """Box length in x (periodic)."""
        return self.nx * self.dx

    @property
    def Ly(self) -> float:
        """Box length in y (periodic)."""
        return self.ny * self.dx


def _read_only(a) -> np.ndarray:
    """Return a contiguous float64 copy of `a` that cannot be modified in place."""
    a = np.array(a, dtype=np.float64)
    a.flags.writeable = False
    return a


def make_grid(nx: int, ny: int, dx: float, x0: float = 0.0, y0: float = 0.0) -> Grid:
    """Build a periodic nx × ny grid with spacing dx whose first point is (x0, y0).

    nx and ny must be odd. Why: an even FFT grid contains the Nyquist wavenumber −π/dx with no +π/dx partner,
    so complex conjugation (part of every time-reversal operator) does not map the discrete σ·p onto itself,
    and an echo could not return F = 1 to round-off.
    Out: Grid with kx = 2π·fftfreq(nx, dx), ky likewise (FFT order).
    Raises ValueError for even or too-small sizes or dx ≤ 0.
    """
    for name, n in (("nx", nx), ("ny", ny)):
        if not isinstance(n, (int, np.integer)) or n < 3:
            raise ValueError(f"{name} must be an integer ≥ 3, got {n!r}")
        if n % 2 == 0:
            raise ValueError(
                f"{name}={n} is even; use an odd size. An even FFT grid has a Nyquist wavenumber with no −k "
                "partner, which breaks the exact time-reversal symmetry of the discrete σ·p."
            )
    if not dx > 0:
        raise ValueError(f"dx must be positive, got {dx}")
    x = x0 + dx * np.arange(nx)
    y = y0 + dx * np.arange(ny)
    kx = 2.0 * np.pi * sfft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * sfft.fftfreq(ny, d=dx)
    X, Y = np.meshgrid(x, y)
    KX, KY = np.meshgrid(kx, ky)
    return Grid(int(nx), int(ny), float(dx), *(_read_only(a) for a in (x, y, kx, ky, X, Y, KX, KY)))


def fft2(psi: np.ndarray) -> np.ndarray:
    """Forward 2D FFT over the last two axes (y, x), unnormalized (scipy/numpy default)."""
    return sfft.fft2(psi, axes=(-2, -1), workers=FFT_WORKERS)


def ifft2(psi_k: np.ndarray) -> np.ndarray:
    """Inverse of `fft2` (includes the 1/(nx·ny) factor), so ifft2(fft2(psi)) == psi."""
    return sfft.ifft2(psi_k, axes=(-2, -1), workers=FFT_WORKERS)


def inner(a: np.ndarray, b: np.ndarray, g: Grid) -> complex:
    """⟨a|b⟩ = Σ conj(a)·b·dA over every component and grid point (the first argument is conjugated)."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return complex(np.vdot(a, b) * g.dA)


def norm2(psi: np.ndarray, g: Grid) -> float:
    """⟨psi|psi⟩, the total probability."""
    return inner(psi, psi, g).real


def check_state(psi: np.ndarray, g: Grid) -> None:
    """Raise unless `psi` is a complex128 array of shape (..., 2, ny, nx).

    Why complex128: complex64 round-off (~1e-7) would hide the 1e-10 echo and norm tests.
    """
    if not isinstance(psi, np.ndarray) or psi.dtype != np.complex128:
        raise TypeError(f"state must be a complex128 ndarray, got {getattr(psi, 'dtype', type(psi))}")
    if psi.ndim < 3 or psi.shape[-3] != 2 or psi.shape[-2:] != g.shape:
        raise ValueError(f"state shape {psi.shape} is not (..., 2, {g.ny}, {g.nx})")
