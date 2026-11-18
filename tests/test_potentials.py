import numpy as np
import pytest

from dirac.potentials import gaussian_bump


def test_gaussian_bump_peak_width_and_reality(grid):
    x0, y0 = grid.x[60], grid.y[70]
    V = gaussian_bump(grid, x0, y0, width=3.0, height=0.1)
    assert V.dtype == np.float64 and V.shape == grid.shape
    assert V[70, 60] == pytest.approx(0.1, rel=1e-15)
    # one width away along x the bump has dropped by e^{-1/2}
    j = int(round(3.0 / grid.dx))
    r = grid.x[60 + j] - x0
    assert V[70, 60 + j] == pytest.approx(0.1 * np.exp(-r**2 / 18.0), rel=1e-13)


def test_gaussian_bump_rejects_bad_width(grid):
    with pytest.raises(ValueError):
        gaussian_bump(grid, 0.0, 0.0, width=0.0, height=1.0)
