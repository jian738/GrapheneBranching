"""★ Strang splitting is 2nd order in dt when V or A is present. Needs kinetic_step.

The kinetic step is exact, so with V = A = 0 there is no splitting error at any dt: a free-only convergence
test would prove nothing. The error ratio for dt → dt/2 → dt/4 must be ≈ 4 (= 2²).
"""
import numpy as np

from dirac.grid import norm2
from dirac.propagate import StrangStepper, propagate

T = 24.0                   # the front crosses the bump during this time (≈ 3.8 λ of travel)
DTS = (0.2, 0.1, 0.05)     # small enough that the dt⁴ term is a minor correction to the ratio


def _states_at_T(grid, psi0, V, Ax, Ay):
    out = []
    for dt in DTS:
        n = int(round(T / dt))
        assert abs(n * dt - T) < 1e-12
        out.append(propagate(psi0, StrangStepper(grid, V, Ax, Ay, 0.0, dt), n))
    return out


def _error_ratio(states, grid):
    e1 = np.sqrt(norm2(states[0] - states[1], grid))
    e2 = np.sqrt(norm2(states[1] - states[2], grid))
    return e1 / e2, e1


def test_second_order_with_potential_bump(grid, front, bump):
    ratio, _ = _error_ratio(_states_at_T(grid, front, bump, 0.0, 0.0), grid)
    assert 3.5 < ratio < 4.5, f"error ratio {ratio:.3f}"


def test_second_order_with_constant_vector_potential(grid, quick_cfg, front):
    A = quick_cfg["constant_A"]
    ratio, _ = _error_ratio(_states_at_T(grid, front, 0.0, A["Ax"], A["Ay"]), grid)
    assert 3.5 < ratio < 4.5, f"error ratio {ratio:.3f}"


def test_free_propagation_is_exact_for_any_dt(grid, front):
    _, e1 = _error_ratio(_states_at_T(grid, front, 0.0, 0.0, 0.0), grid)
    assert e1 < 1e-11
