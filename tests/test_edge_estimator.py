"""Known-answer validation of the rising-edge estimator and the collapse residual (written before any sweep).

Synthetic sweeps use the production geometry (disorder onset 26 λ, window to 149 λ, ε = 0.05 … 0.1, 10 seeds shared
across ε, 8% seed-to-seed jitter, white noise) with d_c ∝ ε^(−2/3) built in. "Scaling" curves keep one shape and only
stretch with d_c; "fixed" curves keep a fixed peak width and background scale. Findings are recorded in
docs/results/run-2.md: the edge estimator is exact for scaling curves, biased for fixed-width ones, and the
collapse residual tells the two regimes apart.
"""
import numpy as np
import pytest

from dirac.diagnostics import collapse_residual, onset_exponent, rising_edge_distance

LAM = 2 * np.pi
X = np.arange(0, 160 * LAM, 0.785)
X_ON = 26 * LAM
EPS = np.array([0.05, 0.059, 0.071, 0.084, 0.1])


def _sweep(width_lam, bg_lam, scaling, seed=0):
    """SI curves (5, 10, nx): Gaussian peak of height 3 at d_c = 30 λ (ε/0.05)^(−2/3) plus a saturating background."""
    rng = np.random.default_rng(seed)
    curves = np.empty((EPS.size, 10, X.size))
    for s in range(10):
        jitter = 1 + 0.08 * rng.standard_normal()
        for e, ep in enumerate(EPS):
            d = 30 * LAM * (ep / 0.05) ** (-2 / 3) * jitter
            stretch = d / (30 * LAM) if scaling else 1.0
            bg = 0.0 if not bg_lam else 1 - np.exp(-np.clip(X - X_ON, 0, None) / (bg_lam * LAM * stretch))
            curves[e, s] = (3 * np.exp(-((X - X_ON - d) / (width_lam * LAM * stretch)) ** 2) + bg
                            + 0.05 * rng.standard_normal(X.size))
    return curves


def _fit(curves, method, smooth_lam):
    return onset_exponent(X, curves, EPS, X_ON, smooth_lam * LAM, x_max=149 * LAM, n_boot=200, seed=1, method=method)


def test_edge_distance_exact_on_a_ramp():
    """SI rising linearly 0 → 2 over 40 λ then falling: half of the 2.0 peak is reached at 20 λ."""
    x = np.arange(0, 100 * LAM, 0.5)
    si = np.interp(x, [0, 40 * LAM, 80 * LAM, 100 * LAM], [0, 2, 0.5, 0.5])
    d = rising_edge_distance(x, si, x_onset=0.0, smooth=0.2, edge_frac=0.5)
    assert d == pytest.approx(20 * LAM, abs=0.5)


def test_edge_distance_is_nan_without_a_peak_or_edge():
    x = np.arange(0, 100 * LAM, 0.5)
    assert np.isnan(rising_edge_distance(x, x / x[-1], x_onset=0.0, smooth=0.2))  # still rising: no peak
    already_high = np.where(x < 50 * LAM, 3.0, 1.0)  # above the level at the onset: no edge inside the window
    assert np.isnan(rising_edge_distance(x, already_high, x_onset=0.0, smooth=0.2))


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        onset_exponent(X, _sweep(5, 0, True)[:, :2], EPS, X_ON, 2.0, n_boot=2, method="median")


def test_edge_estimator_unbiased_for_scaling_curves_with_small_smoothing():
    out = _fit(_sweep(10, 20, scaling=True), "edge", smooth_lam=0.5)
    lo, hi = out["ci95"]
    assert lo <= -2 / 3 <= hi, out["ci95"]
    assert abs(out["slope"] + 2 / 3) < 0.02


@pytest.mark.xfail(strict=True, reason="Known limitation (2026-11-24): smoothing 2.5 λ is comparable to the peak width at "
                   "large ε (≈ 6 λ), which pulls the edge inward and flattens/steepens the slope (−0.724 for scaling "
                   "curves). The production analysis uses 0.5 λ for that reason.")
def test_edge_estimator_biased_when_smoothing_is_comparable_to_peak_width():
    out = _fit(_sweep(10, 20, scaling=True), "edge", smooth_lam=2.5)
    lo, hi = out["ci95"]
    assert lo <= -2 / 3 <= hi


def test_edge_estimator_fails_for_fixed_width_peaks():
    """Negative control: if the peak width does not scale with d_c the edge position does not either, so the
    edge slope is far from −2/3. The first-peak estimator is fine here. This is why the collapse check exists."""
    curves = _sweep(10, 20, scaling=False)
    assert _fit(curves, "edge", 0.5)["slope"] < -0.9
    assert abs(_fit(curves, "peak", 0.5)["slope"] + 2 / 3) < 0.03


def test_collapse_residual_separates_scaling_from_fixed_width_curves():
    res = {}
    for name, scaling in (("scaling", True), ("fixed", False)):
        curves = _sweep(10, 20, scaling)
        out = _fit(curves, "edge", 0.5)
        res[name] = collapse_residual(X, curves.mean(axis=1), out["d_c"], X_ON)["residual"]
    assert res["scaling"] < 0.03 < 0.06 < res["fixed"], res


def test_collapse_residual_is_zero_for_identical_shapes_and_nan_for_missing_d():
    d_c = np.array([20.0, 30.0, 40.0]) * LAM
    f = lambda u: np.exp(-((u - 1.0) / 0.4) ** 2)  # noqa: E731 - one shape, stretched by d_c
    curves = np.stack([f((X - X_ON) / d) for d in d_c])
    assert collapse_residual(X, curves, d_c, X_ON)["residual"] < 1e-3
    assert np.isnan(collapse_residual(X, curves, np.array([20.0, np.nan, 40.0]) * LAM, X_ON)["residual"])
