"""Shared fixtures: the quick config, its grid, and the standard test states (built from configs/quick.toml)."""
from pathlib import Path

import numpy as np
import pytest

from dirac.config import load_config
from dirac.grid import make_grid
from dirac.potentials import gaussian_bump
from dirac.states import gaussian_front, gaussian_packet

QUICK_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "quick.toml"


@pytest.fixture
def quick_cfg():
    """Fresh copy of the quick config for each test (tests may not leak edits into each other)."""
    return load_config(QUICK_CONFIG)


@pytest.fixture
def grid(quick_cfg):
    g = quick_cfg["grid"]
    return make_grid(g["nx"], g["ny"], g["dx"])


@pytest.fixture
def rng():
    return np.random.default_rng(20261118)


@pytest.fixture
def front(grid, quick_cfg):
    """y-uniform plane front on the upper cone."""
    f = quick_cfg["front"]
    return gaussian_front(grid, f["x0"], f["sigma_x"], quick_cfg["physics"]["k0"])


@pytest.fixture
def packet(grid, quick_cfg):
    """2D packet tilted by 30° (the only standard state with ky ≠ 0)."""
    p = quick_cfg["packet"]
    return gaussian_packet(grid, p["x0"], p["y0"], p["sigma_x"], p["sigma_y"], quick_cfg["physics"]["k0"],
                           np.deg2rad(p["theta0_deg"]))


@pytest.fixture
def bump(grid, quick_cfg):
    """Smooth Gaussian potential bump on the front's path."""
    b = quick_cfg["bump"]
    return gaussian_bump(grid, b["x0"], b["y0"], b["width"], b["height"])
