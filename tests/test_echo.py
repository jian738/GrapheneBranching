"""Echo protocol tests. Tests marked ★ need the hand-written single_valley_reversal and fail until it exists.

Quick-grid echo geometry: front σx = 0.6 λ launched at x0 = 6.9 λ (8σ right of the 2 λ layer), 100 steps ≈ 3.2 λ of travel
(centre ends at 10.1 λ, 8σ from the right layer at 15 λ), disorder ε = 0.3 for a clearly non-free echo.
σ = 0.6 λ is the narrowest front whose tail inside the layer is below the guard's 1e-12 at 8σ (measured 1.2e-15; σ = 0.5 λ
gives 1.2e-11 from the k = 0 spinor discontinuity). The ε is test-only; production values live in configs/echo.toml.
The steppers in these tests have NO absorber (W = 0): on this small box the disorder overlaps the front's tail and the weight
inside the layer reaches ~5e-11 within 5 steps (measured), so the 1e-12 guard would trip and any real absorption would
add ~1e-11 errors. Exactness of the palindrome does not depend on the layer; the guard is tested on its own.
"""
import numpy as np
import pytest

from dirac.build import branching_fields, build_echo_setup, echo_steps, front_limit
from dirac.config import load_config
from dirac.echo import (AbsorberContactError, AbsorberGuard, FrontGuard, absorber_weight, fidelity, leading_edge, run_echo,
                        run_echo_multi,
                        single_valley_reversal)
from dirac.grid import fft2, ifft2, norm2
from dirac.propagate import StrangStepper, apply_2x2, kinetic_step, position_matrices, propagate
from dirac.states import gaussian_front

N_STEPS = 100
EPS = 0.3


@pytest.fixture
def setup(grid, quick_cfg):
    """(psi0, fields, stepper) for one seeded disorder landscape on the quick grid; the stepper has no absorber."""
    fields = branching_fields(quick_cfg, grid, EPS, seed=11)
    psi0 = gaussian_front(grid, 6.9 * 2 * np.pi, 0.6 * 2 * np.pi, quick_cfg["physics"]["k0"])
    stepper = StrangStepper(grid, fields["V"], 0.0, 0.0, 0.0, quick_cfg["time"]["dt"])
    return psi0, fields, stepper


def _identity(psi):
    return psi.copy()


# --- plumbing (no reversal operator needed) -------------------------------------------------------------------

def test_fidelity_known_values(grid, front):
    assert fidelity(front, front, grid) == pytest.approx(1.0, abs=1e-13)
    assert fidelity(front, 0.5 * front, grid) == pytest.approx(0.25, abs=1e-13)  # lost norm shows up as F < 1
    assert fidelity(front, np.exp(0.7j) * front, grid) == pytest.approx(1.0, abs=1e-13)  # global phase is free
    other = np.roll(front, 68, axis=-1)  # half the periodic box (8.5 λ) ≫ σ = 0.75 λ
    assert fidelity(front, other, grid) < 1e-12


def test_absorber_weight_counts_only_inside_the_layer(grid):
    W = np.zeros(grid.shape)
    W[:, :10] = 1.0
    psi = np.zeros((2,) + grid.shape, dtype=complex)
    psi[0, 5, 3] = 1.0  # inside
    psi[1, 7, 50] = 1.0  # outside
    assert absorber_weight(psi, W, grid) == pytest.approx(grid.dA, rel=1e-14)


def test_guard_raises_over_tolerance_and_records_the_maximum(grid):
    W = np.zeros(grid.shape)
    W[:, :10] = 1.0
    guard = AbsorberGuard(W, grid, tol=1e-12)
    clean = np.zeros((2,) + grid.shape, dtype=complex)
    clean[0, 5, 50] = 1.0
    guard(clean, 1)
    assert guard.max_weight == 0.0
    dirty = clean.copy()
    dirty[0, 5, 3] = 1.0
    with pytest.raises(AbsorberContactError, match="step 2"):
        guard(dirty, 2)
    assert guard.max_weight > 0


def test_guard_stops_an_echo_launched_into_the_layer(grid, quick_cfg, setup):
    _, fields, stepper = setup
    inside = gaussian_front(grid, 1.0 * 2 * np.pi, 0.5 * 2 * np.pi, 1.0)  # centre inside the 2 λ layer
    with pytest.raises(AbsorberContactError, match="initial state"):
        run_echo(inside, stepper, stepper, _identity, 5, AbsorberGuard(fields["W"], grid))


def test_run_echo_matches_a_hand_computed_fidelity_and_keeps_inputs(grid, setup):
    psi0, fields, stepper = setup
    saved = psi0.copy()
    # tol 1e-9, not the production 1e-12: this box's disorder overlaps the front tail (see the module docstring)
    res = run_echo(psi0, stepper, stepper, _identity, 20, AbsorberGuard(fields["W"], grid, tol=1e-9))
    assert np.array_equal(psi0, saved)  # input untouched
    by_hand = fidelity(saved, propagate(saved, stepper, 40), grid)
    assert res.F == pytest.approx(by_hand, abs=1e-14) and res.n_steps == 20
    assert res.norm_final == pytest.approx(norm2(propagate(saved, stepper, 40), grid), abs=1e-14)
    assert res.max_absorber_weight < 1e-9


def test_run_echo_rejects_different_dt_between_legs(grid, setup):
    psi0, fields, stepper = setup
    other = StrangStepper(grid, fields["V"], 0.0, 0.0, 0.0, 0.1)
    with pytest.raises(ValueError, match="dt"):
        run_echo(psi0, stepper, other, _identity, 5)


def test_run_echo_passes_copies_to_the_reversal(grid, setup):
    """A reversal that works in place must not be able to corrupt the target or the caller's psi0."""
    psi0, _, stepper = setup
    saved = psi0.copy()

    def in_place_negation(psi):
        psi *= -1
        return psi

    run_echo(psi0, stepper, stepper, in_place_negation, 5)
    assert np.array_equal(psi0, saved)


def test_negative_control_no_reversal_gives_tiny_fidelity(setup):
    """Run forward twice with no reversal: the packet is 6.4 λ away from its start, so F ≈ 0 (the test can fail)."""
    psi0, _, stepper = setup
    assert run_echo(psi0, stepper, stepper, _identity, N_STEPS).F < 1e-6


def test_echo_steps_and_setup_from_the_production_config():
    cfg = load_config("configs/echo.toml")
    assert echo_steps(cfg) == round(36 * 2 * np.pi / 0.2)
    assert {"nx", "ny"} <= set(cfg["grid"]) and cfg["grid"]["nx"] % 2 == 1 and cfg["grid"]["ny"] % 2 == 1
    f, d, a = cfg["front"], cfg["disorder"], cfg["absorber"]
    left_edge, right_edge = a["width"], cfg["grid"]["nx"] * cfg["grid"]["dx"] - a["width"]
    assert f["x0"] - 8 * f["sigma_x"] >= left_edge - 1e-9  # front tail clear of the left layer
    centre_end = f["x0"] + cfg["echo"]["travel"]
    assert centre_end + 8 * f["sigma_x"] <= right_edge  # and of the right layer at the reversal
    assert d["x_on"] >= f["x0"] + 3 * f["sigma_x"] - 1e-9 and d["x_off"] <= right_edge


def test_build_echo_setup_returns_one_stepper_for_both_legs(quick_cfg):
    quick_cfg["echo"] = {"travel": 3.2 * 2 * np.pi, "base_seed": 1, "n_seeds": 1}
    quick_cfg["front"].update(x0=6.9 * 2 * np.pi, sigma_x=0.6 * 2 * np.pi)
    out = build_echo_setup(quick_cfg, EPS, 11)
    assert out["n_steps"] == echo_steps(quick_cfg) and out["psi0"].shape == (2,) + out["grid"].shape


# --- ★ echo with the hand-written reversal --------------------------------------------------------------------

def test_disorder_only_echo_is_exact(grid, setup):
    """★ Strang splitting is a palindrome: Θ S Θ⁻¹ = S⁻¹ exactly, so the echo is perfect to round-off."""
    psi0, _, stepper = setup
    res = run_echo(psi0, stepper, stepper, single_valley_reversal, N_STEPS)
    assert abs(res.one_minus_F) < 1e-10, f"1 − F = {res.one_minus_F:.3e}"
    assert abs(res.norm_final - 1) < 1e-10


class _LieTrotter:
    """Test-only first-order stepper S = K(dt)·P(dt) with the same fields: NOT a palindrome, the negative control."""

    def __init__(self, g, V, W, dt):
        self.grid, self.dt = g, dt
        self.P = position_matrices(V, 0.0, 0.0, W, dt)
        self.K = kinetic_step(g.KX, g.KY, dt)

    def step(self, psi):
        return ifft2(apply_2x2(self.K, fft2(apply_2x2(self.P, psi))))


def test_lie_trotter_echo_is_not_exact(grid, quick_cfg, setup):
    """★ Negative control: without the palindrome the echo error is the splitting error, ≫ 1e-10.
    The 1e-8 threshold is an unvalidated guess; read the printed value."""
    psi0, fields, _ = setup
    lt = _LieTrotter(grid, fields["V"], 0.0, quick_cfg["time"]["dt"])
    res = run_echo(psi0, lt, lt, single_valley_reversal, N_STEPS)
    assert res.one_minus_F > 1e-8, f"1 − F = {res.one_minus_F:.3e}"


def test_different_disorder_on_the_return_leg_breaks_the_echo(grid, quick_cfg, setup):
    """★ Negative control (risk 4): the backward leg must use the same H."""
    psi0, fields, stepper = setup
    other = branching_fields(quick_cfg, grid, EPS, seed=12)
    back = StrangStepper(grid, other["V"], 0.0, 0.0, 0.0, quick_cfg["time"]["dt"])
    res = run_echo(psi0, stepper, back, single_valley_reversal, N_STEPS)
    assert res.one_minus_F > 1e-6, f"1 − F = {res.one_minus_F:.3e}"


def test_production_echo_has_no_absorber_but_guards_the_right_edge():
    cfg = load_config("configs/echo.toml")
    s = build_echo_setup(cfg, cfg["disorder"]["eps"], 1000)
    assert np.all(s["stepper"].W == 0)  # unitary evolution: the echo is exact whatever the backscatter does
    guard, g = s["guard_W"], s["grid"]
    assert guard.max() > 0 and np.all(guard[:, g.x < g.x[0] + g.Lx / 2] == 0)  # right edge only
    assert np.all(s["W"] == 0)


# --- direction-aware guard (option 2, 2026-11-25): wrapped left-moving backscatter must not trip it, the front must ---

def _region(grid, x_from_lam):
    return np.where(grid.X >= x_from_lam * 2 * np.pi, 1.0, 0.0)


def test_directional_part_splits_a_front_and_its_reverse(grid, front):
    from dirac.states import directional_part
    right = directional_part(front, grid, +1)
    assert norm2(right - front, grid) < 1e-18  # a +k front is entirely right-moving
    assert norm2(directional_part(front, grid, -1), grid) < 1e-18
    back = single_valley_reversal(front)  # T_v flips k, so the same state now moves left
    assert norm2(directional_part(back, grid, -1) - back, grid) < 1e-18
    assert norm2(directional_part(back, grid, +1), grid) < 1e-18
    with pytest.raises(ValueError):
        directional_part(front, grid, 0)


def test_guard_direction_ignores_leftmovers_but_catches_the_front(grid, front):
    region = _region(grid, 8.0)  # the front sits at 6.9 λ in the quick grid; put the region around it
    right_guard = AbsorberGuard(region, grid, tol=1e-12, direction=+1)
    plain_guard = AbsorberGuard(region, grid, tol=1e-12)
    inside = gaussian_front(grid, 12.0 * 2 * np.pi, 0.75 * 2 * np.pi, 1.0)  # right-moving, inside the region
    with pytest.raises(AbsorberContactError):
        right_guard(inside, 1)
    wrapped = single_valley_reversal(inside)  # same place, moving left: the wrapped-backscatter case
    fresh = AbsorberGuard(region, grid, tol=1e-12, direction=+1)
    fresh(wrapped, 2)  # does not raise
    assert fresh.max_weight < 1e-12
    with pytest.raises(AbsorberContactError):
        plain_guard(wrapped, 3)  # the old guard would have tripped


def test_run_echo_flips_the_guard_direction_on_the_return_leg_and_restores_it(grid, setup):
    psi0, _, stepper = setup
    guard = AbsorberGuard(np.zeros(grid.shape), grid, tol=1e-12, direction=+1)
    seen = []
    orig = guard.check
    guard.check = lambda p, where, **kw: (seen.append((where.split()[0], guard.direction)), orig(p, where, **kw))[1]
    run_echo(psi0, stepper, stepper, single_valley_reversal, 3, guard)
    assert {d for w, d in seen if w == "forward"} == {1} and {d for w, d in seen if w == "backward"} == {-1}
    assert guard.direction == +1


def test_unguarded_leg_records_but_does_not_raise_while_strict_legs_still_do(grid, setup):
    psi0, _, stepper = setup
    region = np.where(grid.X >= 62.0, 1.0, 0.0)  # the front reaches it only late on the return leg (identity reversal)
    w_fwd = absorber_weight(propagate(psi0, stepper, 20), region, grid)
    w_end = absorber_weight(propagate(psi0, stepper, 40), region, grid)
    assert w_end > 20 * w_fwd, (w_fwd, w_end)  # the setup separates the legs
    tol = np.sqrt(w_fwd * w_end)
    with pytest.raises(AbsorberContactError, match="backward"):
        run_echo_multi(psi0, stepper, {"a": stepper}, _identity, 20, AbsorberGuard(region, grid, tol=tol))
    guard = AbsorberGuard(region, grid, tol=tol)
    res = run_echo_multi(psi0, stepper, {"a": stepper}, _identity, 20, guard, unguarded=("a",))["a"]
    assert res.max_absorber_weight == pytest.approx(w_end, rel=1e-6) and res.max_absorber_weight > tol


# --- front-position guard (2026-11-25): trips on where the front is, ignores wrapped weight ---

def test_leading_edge_of_a_gaussian_front_is_x0_plus_2p33_sigma(grid):
    sigma = 0.75 * 2 * np.pi
    psi = gaussian_front(grid, 6.0 * 2 * np.pi, sigma, 1.0)
    expected = 6.0 * 2 * np.pi + 2.326 * sigma  # 99% point of |psi|² ∝ exp(-(x-x0)²/2σ²)
    assert leading_edge(psi, grid, 0.99) == pytest.approx(expected, abs=grid.dx)
    with pytest.raises(ValueError):
        leading_edge(psi, grid, 1.0)


def test_front_guard_ignores_tiny_wrapped_weight_but_catches_the_front(grid):
    region = np.where(grid.X >= 12.0 * 2 * np.pi, 1.0, 0.0)
    limit = 11.0 * 2 * np.pi
    far = gaussian_front(grid, 4.0 * 2 * np.pi, 0.75 * 2 * np.pi, 1.0)
    wrapped = far.copy()
    wrapped[0, :, -5] += 1e-4  # amplitude 1e-4 -> weight ~1e-8 per site: stands in for the wrapped backscatter
    guard = FrontGuard(region, grid, limit)
    guard(far, 1)
    guard(wrapped, 2)  # does not raise although weight sits inside the region
    assert guard.max_weight > 1e-9 and guard.max_edge < limit
    near = gaussian_front(grid, 10.0 * 2 * np.pi, 0.75 * 2 * np.pi, 1.0)
    with pytest.raises(AbsorberContactError, match="reached"):
        guard(near, 3)
    guard.check(near, "record only", strict=False)  # records, never raises
    assert guard.max_edge >= limit


def test_front_guard_sees_a_small_transmitted_part_of_a_split_front(grid):
    region = np.where(grid.X >= 12.0 * 2 * np.pi, 1.0, 0.0)
    low = gaussian_front(grid, 4.0 * 2 * np.pi, 0.75 * 2 * np.pi, 1.0)
    high = gaussian_front(grid, 10.5 * 2 * np.pi, 0.75 * 2 * np.pi, 1.0)
    split = np.sqrt(0.95) * low + np.sqrt(0.05) * high  # 5% of the weight has run ahead
    assert leading_edge(split, grid, 0.99) > 10.0 * 2 * np.pi  # a median would sit near 4 λ and miss it
    with pytest.raises(AbsorberContactError):
        FrontGuard(region, grid, 11.0 * 2 * np.pi)(split, 1)


def test_production_front_limit_is_eight_widths_before_the_region():
    cfg = load_config("configs/echo.toml")
    s = build_echo_setup(cfg, cfg["disorder"]["eps"], 1000)
    g = s["grid"]
    region_start = g.X[s["guard_W"] > 0].min()
    assert front_limit(cfg, g) == pytest.approx(region_start - 8 * 1.5 * 2 * np.pi)
    assert front_limit(cfg, g) > 17.0 * 2 * np.pi + 36.0 * 2 * np.pi  # the planned end point (53 λ) is inside the limit
