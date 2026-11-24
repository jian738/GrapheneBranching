"""Known-case validation of the branched-flow measures (CLAUDE.md: validate a measure before using it as evidence)."""
import numpy as np
import pytest

from dirac.diagnostics import (DensitySnapshots, FluenceAccumulator, bootstrap_ci, branch_entropy,
                               first_caustic_distance, fit_power_law, onset_exponent, scintillation_index)

EULER_GAMMA = 0.5772156649015329


def _speckle(rng, shape):
    """|complex Gaussian|²: fully developed speckle, exponential intensity with mean 1."""
    z = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    return np.abs(z) ** 2


# --- observers ------------------------------------------------------------------------------------------------

def test_fluence_accumulates_density_times_dt(grid, front):
    acc = FluenceAccumulator(grid, dt=0.2)
    for k in range(1, 4):
        acc(front, k)
    assert np.allclose(acc.fluence, 3 * 0.2 * np.sum(np.abs(front) ** 2, axis=0), rtol=1e-14, atol=0)


def test_snapshots_store_only_requested_steps(grid, front):
    snaps = DensitySnapshots([2, 5])
    psi = front.copy()
    for k in range(1, 7):
        snaps(psi, k)
    assert sorted(snaps.frames) == [2, 5]
    psi[:] = 0  # later changes to psi must not reach a stored frame
    assert snaps.frames[2].max() > 0


# --- scintillation index --------------------------------------------------------------------------------------

def test_si_uniform_is_zero_and_speckle_is_one(rng):
    assert np.all(scintillation_index(np.full((50, 7), 3.0)) == 0)
    si = scintillation_index(_speckle(rng, (200_000, 3)), axis=0)
    assert np.all(np.abs(si - 1) < 0.05), si  # SE ≈ 0.01 for 2e5 exponential samples


def test_si_is_scale_invariant_and_nan_without_intensity(rng):
    I = _speckle(rng, (100, 5))
    assert np.allclose(scintillation_index(I), scintillation_index(7.5 * I), rtol=1e-13)
    I[:, 2] = 0
    assert np.isnan(scintillation_index(I)[2])


def test_si_of_bright_branches_is_large():
    I = np.zeros((100, 1))
    I[:5] = 1.0  # 5% of the width carries all the intensity
    assert scintillation_index(I)[0] == pytest.approx(19.0)  # 1/0.05 − 1


# --- entropy --------------------------------------------------------------------------------------------------

def test_entropy_known_cases(rng):
    N = 64
    assert branch_entropy(np.ones((N, 3)))[0] == pytest.approx(np.log(N), rel=1e-14)
    one = np.zeros((N, 1))
    one[10] = 2.0
    assert branch_entropy(one)[0] == 0.0
    S = branch_entropy(_speckle(rng, (200_000, 2)), axis=0)
    assert np.all(np.abs(S - (np.log(200_000) - (1 - EULER_GAMMA))) < 0.02)


def test_entropy_whole_sheet_and_scale_invariance(rng):
    I = _speckle(rng, (30, 40))
    assert np.ndim(branch_entropy(I, axis=None)) == 0
    assert branch_entropy(I, axis=None) == pytest.approx(branch_entropy(3 * I, axis=None), rel=1e-13)
    assert branch_entropy(I).shape == (40,)


# --- first caustic distance -----------------------------------------------------------------------------------

def _synthetic_si(x, x_peak, rng=None, noise=0.0, early_bump=0.0):
    """SI rising from 0 to a peak of 3 at x_peak, decaying to 1 after; optional noise and a small early bump."""
    si = 3.0 * np.exp(-((x - x_peak) / 15.0) ** 2) + (1 - np.exp(-np.clip(x - x_peak, 0, None) / 20.0))
    si += early_bump * np.exp(-((x - 20.0) / 3.0) ** 2)
    if rng is not None:
        si += noise * rng.standard_normal(x.size)
    return si


def test_first_caustic_recovers_known_peak(rng):
    x = np.arange(0, 400, 0.785)
    d = first_caustic_distance(x, _synthetic_si(x, 150.0, rng, noise=0.05), x_onset=10.0, smooth=8.0)
    assert abs(d - 140.0) < 3.0


def test_first_caustic_skips_small_early_bump():
    x = np.arange(0, 400, 0.785)
    d = first_caustic_distance(x, _synthetic_si(x, 150.0, early_bump=0.6), x_onset=0.0, smooth=2.0)
    assert abs(d - 150.0) < 2.0


def test_first_caustic_is_nan_when_domain_too_short():
    x = np.arange(0, 400, 0.785)
    assert np.isnan(first_caustic_distance(x, _synthetic_si(x, 150.0), x_onset=0.0, smooth=4.0, x_max=120.0))


# --- fits and intervals ---------------------------------------------------------------------------------------

def test_power_law_fit_is_exact_on_exact_data():
    eps = np.array([0.05, 0.07, 0.1])
    slope, intercept = fit_power_law(eps, 3.0 * eps ** (-2 / 3))
    assert slope == pytest.approx(-2 / 3, abs=1e-12) and intercept == pytest.approx(np.log(3.0), abs=1e-12)


def test_onset_exponent_recovers_slope_and_ci_covers_it(rng):
    """Synthetic sweep with d_c = 60 ε^(−2/3) and seed-to-seed scatter: the CI must cover −2/3."""
    x = np.arange(0, 1000, 0.785)
    eps = np.array([0.05, 0.059, 0.071, 0.084, 0.1])
    n_seeds = 10
    curves = np.empty((eps.size, n_seeds, x.size))
    for s in range(n_seeds):
        jitter = 1 + 0.08 * rng.standard_normal()  # shared across ε: the same landscape at every ε
        for e, ep in enumerate(eps):
            curves[e, s] = _synthetic_si(x, 10.0 + 60.0 * ep ** (-2 / 3) * jitter, rng, noise=0.05)
    out = onset_exponent(x, curves, eps, x_onset=10.0, smooth=8.0, n_boot=300, seed=1)
    lo, hi = out["ci95"]
    assert lo < -2 / 3 < hi and hi - lo > 0
    assert abs(out["slope"] + 2 / 3) < 0.1
    assert out["n_boot_valid"] == 300
    again = onset_exponent(x, curves, eps, x_onset=10.0, smooth=8.0, n_boot=300, seed=1)
    assert again["ci95"] == out["ci95"]  # fixed bootstrap seed → reproducible interval


def test_bootstrap_ci_covers_mean_with_expected_width(rng):
    samples = rng.normal(5.0, 2.0, 400)
    lo, hi = bootstrap_ci(samples, n_boot=4000, seed=3)
    assert lo < samples.mean() < hi
    assert hi - lo == pytest.approx(2 * 1.96 * 2.0 / np.sqrt(400), rel=0.15)


@pytest.mark.xfail(strict=True, reason="Known limitation (found 2026-11-23): with a broad SI peak (10 λ vs d_c ≈ 20–30 λ) "
                   "on a rising background, the first-peak estimator flattens the slope (−0.653, CI excludes −2/3). "
                   "Narrow peaks or a flat background are unbiased. Estimator choice is pending the pilot run.")
def test_onset_estimator_unbiased_for_broad_peak_on_rising_background():
    lam = 2 * np.pi
    x = np.arange(0, 160 * lam, 0.785)
    eps = np.array([0.05, 0.059, 0.071, 0.084, 0.1])
    rng = np.random.default_rng(0)
    curves = np.empty((eps.size, 10, x.size))
    for s in range(10):
        jitter = 1 + 0.08 * rng.standard_normal()
        for e, ep in enumerate(eps):
            xp = 26 * lam + 30 * lam * (ep / 0.05) ** (-2 / 3) * jitter
            background = 1 - np.exp(-np.clip(x - 26 * lam, 0, None) / (20 * lam))
            curves[e, s] = (3 * np.exp(-((x - xp) / (10 * lam)) ** 2) + background
                            + 0.05 * rng.standard_normal(x.size))
    out = onset_exponent(x, curves, eps, x_onset=26 * lam, smooth=2.5 * lam, x_max=149 * lam, n_boot=300, seed=1)
    lo, hi = out["ci95"]
    assert lo <= -2 / 3 <= hi
