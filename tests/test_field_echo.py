"""Echo with a real magnetic strip: kept B versus flipped B. Tests marked ★ need your single_valley_reversal.

Quick-grid geometry as in test_echo.py (front σx = 0.6 λ at 6.9 λ, 100 steps, no absorber). Strip x = 8…12 λ, edge 0.5 λ,
Ay returned to 0 at 16 λ (the front never gets there). β = 0.5 means b = 0.5 / 4 λ.
"""
import numpy as np
import pytest

from dirac.build import build_field_echo
from dirac.echo import run_echo, run_echo_multi, single_valley_reversal
from dirac.grid import inner
from dirac.propagate import StrangStepper, propagate

LAM = 2 * np.pi
N_STEPS = 100


@pytest.fixture
def cfg(quick_cfg):
    quick_cfg["front"].update(x0=6.9 * LAM, sigma_x=0.6 * LAM)
    quick_cfg["echo"] = {"travel": 20.0, "base_seed": 1, "n_seeds": 1}
    quick_cfg["absorber"]["strength"] = 0.0  # see test_echo.py: the quick box cannot keep the layer clear
    quick_cfg["field"] = {"x1": 8 * LAM, "x2": 12 * LAM, "edge": 0.5 * LAM, "x_reset": 16 * LAM, "reset_w": 0.2 * LAM}
    return quick_cfg


def _setup(cfg, eps, beta, seed=11):
    s = build_field_echo(cfg, eps, seed, beta)
    assert s["n_steps"] == N_STEPS
    return s


def test_flipped_stepper_uses_exactly_the_negated_arrays(cfg):
    s = _setup(cfg, 0.3, 0.5)
    assert np.array_equal(s["flipped"].Ay, -s["forward"].Ay) and np.array_equal(s["flipped"].Ax, -s["forward"].Ax)
    assert np.array_equal(s["flipped"].V, s["forward"].V) and np.array_equal(s["flipped"].W, s["forward"].W)
    assert s["b"] * s["width"] == pytest.approx(0.5)  # beta = B w / k0 with k0 = 1


def test_beta_zero_means_no_field(cfg):
    s = _setup(cfg, 0.3, 0.0)
    assert np.all(s["forward"].Ay == 0)


def test_shared_forward_leg_gives_the_same_result_as_separate_echoes(cfg):
    s = _setup(cfg, 0.3, 0.5)
    ident = lambda p: p.copy()  # noqa: E731 - plumbing test, no reversal operator involved
    both = run_echo_multi(s["psi0"], s["forward"], {"kept": s["forward"], "flipped": s["flipped"]}, ident, 20)
    assert both["kept"].F == run_echo(s["psi0"], s["forward"], s["forward"], ident, 20).F
    assert both["flipped"].F == run_echo(s["psi0"], s["forward"], s["flipped"], ident, 20).F
    assert both["kept"].norm_forward == both["flipped"].norm_forward  # one forward leg


def test_flipped_echo_is_exact(cfg):
    """★ T_v turns H(A) into H(−A), so a return leg with −A undoes the forward leg: F = 1 for any disorder and field."""
    s = _setup(cfg, 0.3, 0.5)
    res = run_echo(s["psi0"], s["forward"], s["flipped"], single_valley_reversal, N_STEPS)
    assert abs(res.one_minus_F) < 1e-10, f"1 − F = {res.one_minus_F:.3e}"


def test_kept_echo_equals_overlap_of_two_forward_runs(cfg):
    """★ Θ S(A) Θ⁻¹ = S(−A)⁻¹, so F_kept = |⟨S(−A)ⁿψ0 | S(A)ⁿψ0⟩|²: an independent check of T_v and the plumbing."""
    s = _setup(cfg, 0.3, 0.5)
    kept = run_echo(s["psi0"], s["forward"], s["forward"], single_valley_reversal, N_STEPS)
    a = propagate(s["psi0"], s["forward"], N_STEPS)
    b = propagate(s["psi0"], s["flipped"], N_STEPS)
    by_overlap = abs(inner(b, a, s["grid"])) ** 2
    assert kept.F == pytest.approx(by_overlap, abs=1e-10)
    assert 1 - kept.F > 1e-4, f"kept 1 − F = {1 - kept.F:.3e}"  # the field must actually break the echo (unvalidated bound)


def test_clean_kept_echo_equals_sigma_x_expectation_squared(cfg):
    """★ V = 0, y-uniform front: the mirror σx·R_y maps H(A) to H(−A), so F_kept = ⟨σx⟩² of the forward state."""
    # σ = 0.75 λ, not 0.6 λ: the identity needs ψ0 to be a σx eigenstate, which fails by the kx < 0 tail of the front.
    # Measured |F − ⟨σx⟩²| = 2.3e-10 at σ = 0.6 λ (tail weight ~1e-13); production σ = 1.5 λ makes it negligible.
    cfg["front"]["sigma_x"] = 0.75 * LAM
    s = _setup(cfg, 0.0, 0.5)
    kept = run_echo(s["psi0"], s["forward"], s["forward"], single_valley_reversal, N_STEPS)
    psi1 = propagate(s["psi0"], s["forward"], N_STEPS)
    sx = inner(psi1, np.stack([psi1[1], psi1[0]]), s["grid"]).real / inner(psi1, psi1, s["grid"]).real
    assert kept.F == pytest.approx(sx**2, abs=1e-10), f"F_kept = {kept.F:.6f}, <sigma_x>² = {sx**2:.6f}"
    assert sx**2 < 0.999  # the field turned the rays: the test is not trivially 1 = 1 (unvalidated bound)


def test_production_config_has_a_periodic_vector_potential_at_the_seam():
    """Found 2026-11-25: x_reset = 82 λ left 1% of B·w at the right edge, a jump at the x-FFT seam. Now < 1e-4."""
    from dirac.config import load_config

    prod = load_config("configs/echo.toml")
    s = build_field_echo(prod, 0.1, 1000, 0.5)
    seam = abs(s["forward"].Ay[0, -1] - s["forward"].Ay[0, 0])
    assert seam < 1e-4 * s["b"] * s["width"], seam / (s["b"] * s["width"])
    layer_start = prod["grid"]["nx"] * prod["grid"]["dx"] - prod["absorber"]["width"]
    assert prod["field"]["x_reset"] >= layer_start - 1e-9  # the reset happens inside the right layer
