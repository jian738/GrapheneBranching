"""★ The production absorbing layer (configs/branching.toml) absorbs a front and reflects little. Needs kinetic_step.

Not yet validated: the thresholds are my estimates. If this fails with kinetic_step passing its own tests, the
layer parameters (a physical choice) need discussion, not a silent change.
"""
from pathlib import Path

import numpy as np

from dirac.config import load_config
from dirac.grid import make_grid, norm2
from dirac.potentials import absorbing_layer
from dirac.propagate import StrangStepper, propagate
from dirac.states import directional_weights, gaussian_front

PRODUCTION = Path(__file__).resolve().parents[1] / "configs" / "branching.toml"


def test_production_absorber_absorbs_and_barely_reflects():
    cfg = load_config(PRODUCTION)
    lam = 2 * np.pi / cfg["physics"]["k0"]
    dt, a, f = cfg["time"]["dt"], cfg["absorber"], cfg["front"]
    g = make_grid(729, 15, cfg["grid"]["dx"])  # 91 λ long; y-uniform front, so a thin strip in y is enough
    W = absorbing_layer(g, a["width"], a["strength"])
    psi0 = gaussian_front(g, 50 * lam, f["sigma_x"], cfg["physics"]["k0"])  # production front width
    # The double layer spans 86–96 λ (periodic). After 58 λ of travel the front centre is 4σ past it,
    # while anything reflected at ~86 λ is still in the interior moving left.
    psi = propagate(psi0, StrangStepper(g, 0.0, 0.0, 0.0, W, dt), int(round(58 * lam / dt)))
    transmitted, reflected = directional_weights(psi, g)
    assert reflected < 1e-4, f"reflected weight {reflected:.2e}"
    assert transmitted < 1e-4, f"transmitted weight {transmitted:.2e}"
    assert norm2(psi, g) < 2e-4
