"""★ Free propagation with the hand-written kinetic_step: norm, speed, band, reversibility.
These need kinetic_step. If test_kinetic_stub.py passes but these fail, the bug is in the stepper, not the stub."""
import numpy as np

from dirac.grid import norm2
from dirac.propagate import StrangStepper, propagate
from dirac.states import band_weights, centroid, expected_velocity

N_NORM = 1000       # CLAUDE.md: norm conserved to 1e-10 over a long run
N_SPEED = 50        # T = 10 (≈ 1.6 λ): short enough that the packets stay ≥ 7σ from the periodic edges


def _free(grid, dt):
    return StrangStepper(grid, 0.0, 0.0, 0.0, 0.0, dt)


def test_norm_conserved_over_1000_steps(grid, quick_cfg, front):
    psi = propagate(front, _free(grid, quick_cfg["time"]["dt"]), N_NORM)
    assert abs(norm2(psi, grid) - 1) < 1e-10


def test_front_moves_at_speed_one(grid, quick_cfg, front):
    dt = quick_cfg["time"]["dt"]
    x0, _ = centroid(front, grid)
    x1, _ = centroid(propagate(front, _free(grid, dt), N_SPEED), grid)
    assert abs((x1 - x0) / (N_SPEED * dt) - 1) < 1e-8


def test_tilted_packet_moves_at_cone_velocity(grid, quick_cfg, packet):
    """Centroid velocity = <k_hat> (slightly below 1 because of the packet's momentum spread); checks ky handling."""
    dt = quick_cfg["time"]["dt"]
    T = N_SPEED * dt
    x0, y0 = centroid(packet, grid)
    x1, y1 = centroid(propagate(packet, _free(grid, dt), N_SPEED), grid)
    vx, vy = expected_velocity(packet, grid)
    assert abs((x1 - x0) / T - vx) < 1e-8 and abs((y1 - y0) / T - vy) < 1e-8


def test_packet_stays_on_upper_cone(grid, quick_cfg, packet):
    psi = propagate(packet, _free(grid, quick_cfg["time"]["dt"]), 200)
    assert band_weights(psi, grid)[1] < 1e-10


def test_step_then_reversed_step_returns_state(grid, quick_cfg, packet, bump):
    """S(−dt)·S(dt) = 𝟙 with a potential and a vector potential present (the core of the exact echo)."""
    dt = quick_cfg["time"]["dt"]
    A = quick_cfg["constant_A"]
    fwd = StrangStepper(grid, bump, A["Ax"], A["Ay"], 0.0, dt)
    back = StrangStepper(grid, bump, A["Ax"], A["Ay"], 0.0, -dt)
    assert np.max(np.abs(back.step(fwd.step(packet)) - packet)) < 1e-12
