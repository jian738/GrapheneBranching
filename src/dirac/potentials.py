"""Scalar potentials on the grid. Phase 1 needs only the smooth bump used by the dt-convergence test;
the correlated random potential and absorbing layers are added in Phase 2."""
from __future__ import annotations

import numpy as np

from .grid import Grid


def gaussian_bump(g: Grid, x0: float, y0: float, width: float, height: float) -> np.ndarray:
    """V(x, y) = height · exp(−((x−x0)² + (y−y0)²) / (2 width²)). Out: real float64 (ny, nx)."""
    if not width > 0:
        raise ValueError(f"width must be positive, got {width}")
    r2 = (g.X - x0) ** 2 + (g.Y - y0) ** 2
    return height * np.exp(-r2 / (2.0 * width**2))
