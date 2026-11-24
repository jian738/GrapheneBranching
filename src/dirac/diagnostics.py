"""Branched-flow measures and their statistics.

- Observers for `propagate`: time-integrated density (fluence) and |ψ|² snapshots.
- Scintillation index SI = ⟨I²⟩/⟨I⟩² − 1 and branched-flow entropy S = −Σ p ln p of an intensity map.
- First-caustic distance (first peak of the smoothed SI), the log–log onset fit, and bootstrap intervals.
Each measure is validated on known cases in tests/test_diagnostics.py before it is used as evidence.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .grid import Grid


# --- observers ------------------------------------------------------------------------------------------------

class FluenceAccumulator:
    """Observer that accumulates the time-integrated density I(y, x) = Σ_t |ψ|² dt (summed over components).

    The fluence approximates the stationary flow pattern at the packet's energy, so one run gives SI(x) at every x.
    """

    def __init__(self, g: Grid, dt: float):
        self.dt = float(dt)
        self.fluence = np.zeros(g.shape)

    def __call__(self, psi: np.ndarray, step: int) -> None:
        density = np.sum(np.abs(psi) ** 2, axis=tuple(range(psi.ndim - 2)))
        self.fluence += density * self.dt


class DensitySnapshots:
    """Observer that stores a copy of |ψ|² (summed over components) at the requested step numbers."""

    def __init__(self, steps):
        self.steps = set(int(s) for s in steps)
        self.frames: dict[int, np.ndarray] = {}

    def __call__(self, psi: np.ndarray, step: int) -> None:
        if step in self.steps:
            self.frames[step] = np.sum(np.abs(psi) ** 2, axis=tuple(range(psi.ndim - 2)))


# --- measures -------------------------------------------------------------------------------------------------

def scintillation_index(I: np.ndarray, axis=-2) -> np.ndarray:
    """SI = ⟨I²⟩/⟨I⟩² − 1, averaging over `axis` (default: y, so the result is SI(x)).

    Known cases: uniform intensity → 0; fully developed speckle (exponential I) → 1; branches → > 1.
    Positions with ⟨I⟩ = 0 give NaN (no intensity, no SI). Scale-invariant in I.
    """
    I = np.asarray(I, dtype=float)
    m1 = np.mean(I, axis=axis)
    m2 = np.mean(I**2, axis=axis)
    out = np.full(np.shape(m1), np.nan)
    np.divide(m2, m1**2, out=out, where=m1 > 0)
    return out - 1.0


def branch_entropy(I: np.ndarray, axis=-2) -> np.ndarray:
    """Branched-flow entropy S = −Σ p ln p with p = I / Σ I over `axis` (0 ln 0 = 0).

    axis=-2 (default): transverse entropy S(x) of each column. axis=None: one number for the whole map, the
    whole-sheet version in the walkthrough. Known cases: uniform over N cells → ln N; one cell → 0;
    speckle → ln N − (1 − γ), γ = Euler's constant. Ding et al.'s exact definition is still to be checked.
    """
    I = np.asarray(I, dtype=float)
    total = np.sum(I, axis=axis, keepdims=True)
    p = np.divide(I, total, out=np.zeros_like(I), where=total > 0)
    plogp = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    return -np.sum(plogp, axis=axis)


def first_caustic_distance(x, si, x_onset: float, smooth: float, rel_height: float = 0.5,
                           x_max: float | None = None) -> float:
    """Distance from x_onset to the first peak of the smoothed SI(x).

    In:  x (nx,), si (nx,), x_onset (where disorder starts), smooth (Gaussian smoothing std, x units),
         rel_height: the first local maximum counts only if it reaches rel_height × the largest smoothed SI in
         the window (skips noise wiggles before the caustic), x_max: right end of the analysis window.
    Out: x_peak − x_onset, or NaN if no qualifying peak lies inside the window (e.g. SI still rising at x_max:
         the domain is too short, which must be reported, not hidden).
    """
    x = np.asarray(x, dtype=float)
    si = np.asarray(si, dtype=float)
    dx = x[1] - x[0]
    s = gaussian_filter1d(si, sigma=smooth / dx, mode="nearest")
    x_max = x[-1] if x_max is None else x_max
    idx = np.flatnonzero((x >= x_onset) & (x <= x_max))
    if idx.size < 3:
        return float("nan")
    sw = s[idx]
    threshold = rel_height * np.max(sw)
    for i in range(1, sw.size - 1):
        if sw[i] >= sw[i - 1] and sw[i] > sw[i + 1] and sw[i] >= threshold:
            return float(x[idx[i]] - x_onset)
    return float("nan")


# --- fits and intervals ---------------------------------------------------------------------------------------

def fit_power_law(eps, d):
    """Least-squares fit of log d = slope · log eps + intercept. Out: (slope, intercept)."""
    slope, intercept = np.polyfit(np.log(np.asarray(eps, float)), np.log(np.asarray(d, float)), 1)
    return float(slope), float(intercept)


def onset_exponent(x, si_curves, eps, x_onset: float, smooth: float, rel_height: float = 0.5,
                   x_max: float | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Onset exponent from SI curves with a bootstrap over disorder seeds.

    In:  si_curves (n_eps, n_seeds, nx): SI(x) per ε and seed, with the SAME seeds at every ε.
         d_c(ε) is the first-caustic distance of the seed-averaged SI.
    Out: dict with slope, intercept, d_c (n_eps,), ci95 (lo, hi) for the slope, n_boot_valid.
    Bootstrap: resample seeds with replacement, using the same resampled seeds for every ε (the seed is the
    unit, and landscapes are shared across ε), then refit. Resamples where any d_c is NaN are dropped and
    counted; a low n_boot_valid means the domain is too short for some ε.
    """
    si_curves = np.asarray(si_curves, float)
    n_eps, n_seeds, _ = si_curves.shape

    def d_of(curves):
        return np.array([first_caustic_distance(x, curves[e].mean(axis=0), x_onset, smooth, rel_height, x_max)
                         for e in range(n_eps)])

    d_c = d_of(si_curves)
    slope, intercept = fit_power_law(eps, d_c) if np.all(np.isfinite(d_c)) else (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_seeds, n_seeds)
        d_b = d_of(si_curves[:, pick, :])
        if np.all(np.isfinite(d_b)):
            boot.append(fit_power_law(eps, d_b)[0])
    lo, hi = (np.percentile(boot, [2.5, 97.5]) if boot else (float("nan"), float("nan")))
    return {"slope": slope, "intercept": intercept, "d_c": d_c, "ci95": (float(lo), float(hi)),
            "n_boot_valid": len(boot)}


def bootstrap_ci(samples, stat=np.mean, n_boot: int = 10_000, seed: int = 0, level: float = 0.95):
    """Percentile bootstrap interval of stat(samples), resampling along axis 0. Out: (lo, hi)."""
    samples = np.asarray(samples)
    rng = np.random.default_rng(seed)
    n = samples.shape[0]
    values = np.array([stat(samples[rng.integers(0, n, n)]) for _ in range(n_boot)])
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return float(lo), float(hi)
