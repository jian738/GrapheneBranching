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


def _first_peak(x, si, x_onset, smooth, rel_height, x_max):
    """Smooth SI and find its first qualifying peak inside [x_onset, x_max].

    Out: (xs, sw, i) with xs, sw the window's x and smoothed SI and i the peak index in them, or None if no
    local maximum reaches rel_height × the window maximum (the domain is too short, or SI is still rising).
    """
    x = np.asarray(x, dtype=float)
    dx = x[1] - x[0]
    s = gaussian_filter1d(np.asarray(si, dtype=float), sigma=smooth / dx, mode="nearest")
    x_max = x[-1] if x_max is None else x_max
    idx = np.flatnonzero((x >= x_onset) & (x <= x_max))
    if idx.size < 3:
        return None
    xs, sw = x[idx], s[idx]
    threshold = rel_height * np.max(sw)
    for i in range(1, sw.size - 1):
        if sw[i] >= sw[i - 1] and sw[i] > sw[i + 1] and sw[i] >= threshold:
            return xs, sw, i
    return None


def first_caustic_distance(x, si, x_onset: float, smooth: float, rel_height: float = 0.5,
                           x_max: float | None = None) -> float:
    """Distance from x_onset to the first peak of the smoothed SI(x).

    In:  x (nx,), si (nx,), x_onset (where disorder starts), smooth (Gaussian smoothing std, x units),
         rel_height: the first local maximum counts only if it reaches rel_height × the largest smoothed SI in
         the window (skips noise wiggles before the caustic), x_max: right end of the analysis window.
    Out: x_peak − x_onset, or NaN if no qualifying peak lies inside the window (e.g. SI still rising at x_max:
         the domain is too short, which must be reported, not hidden).
    """
    found = _first_peak(x, si, x_onset, smooth, rel_height, x_max)
    return float("nan") if found is None else float(found[0][found[2]] - x_onset)


def rising_edge_distance(x, si, x_onset: float, smooth: float, edge_frac: float = 0.5,
                         rel_height: float = 0.5, x_max: float | None = None) -> float:
    """Distance from x_onset to where the smoothed SI first rises to edge_frac × its first-peak height.

    In:  as first_caustic_distance, plus edge_frac in (0, 1): the fraction of the first peak's height that
         defines the edge.
    Out: x_edge − x_onset (linear interpolation between grid points), or NaN when there is no first peak.
    Why: if SI(x) keeps one shape and only stretches with d_c(ε), any fixed-fraction crossing scales exactly
    like d_c whatever the peak width, so the exponent does not depend on how broad the peak is. The first-peak
    position shares that property but is also pulled by a broad top and a sloping background.
    """
    found = _first_peak(x, si, x_onset, smooth, rel_height, x_max)
    if found is None:
        return float("nan")
    xs, sw, ip = found
    level = edge_frac * sw[ip]
    below = np.flatnonzero(sw[: ip + 1] < level)
    if below.size == 0:  # SI is already above the level at x_onset: no edge inside the window
        return float("nan")
    j = below[-1]  # last point below the level before the peak; the crossing lies between j and j + 1
    frac = (level - sw[j]) / (sw[j + 1] - sw[j])
    return float(xs[j] + frac * (xs[j + 1] - xs[j]) - x_onset)


# --- fits and intervals ---------------------------------------------------------------------------------------

def fit_power_law(eps, d):
    """Least-squares fit of log d = slope · log eps + intercept. Out: (slope, intercept)."""
    slope, intercept = np.polyfit(np.log(np.asarray(eps, float)), np.log(np.asarray(d, float)), 1)
    return float(slope), float(intercept)


def onset_exponent(x, si_curves, eps, x_onset: float, smooth: float, rel_height: float = 0.5,
                   x_max: float | None = None, n_boot: int = 2000, seed: int = 0,
                   method: str = "peak", edge_frac: float = 0.5) -> dict:
    """Onset exponent from SI curves with a bootstrap over disorder seeds.

    In:  si_curves (n_eps, n_seeds, nx): SI(x) per ε and seed, with the SAME seeds at every ε.
         d_c(ε) is, for method "peak", the first-caustic distance of the seed-averaged SI; for method "edge",
         the rising-edge distance at edge_frac of the first-peak height (rising_edge_distance).
    Out: dict with slope, intercept, d_c (n_eps,), ci95 (lo, hi) for the slope, n_boot_valid.
    Bootstrap: resample seeds with replacement, using the same resampled seeds for every ε (the seed is the
    unit, and landscapes are shared across ε), then refit. Resamples where any d_c is NaN are dropped and
    counted; a low n_boot_valid means the domain is too short for some ε.
    """
    if method not in ("peak", "edge"):
        raise ValueError(f"method must be 'peak' or 'edge', got {method!r}")
    si_curves = np.asarray(si_curves, float)
    n_eps, n_seeds, _ = si_curves.shape

    def one(curve):
        if method == "peak":
            return first_caustic_distance(x, curve, x_onset, smooth, rel_height, x_max)
        return rising_edge_distance(x, curve, x_onset, smooth, edge_frac, rel_height, x_max)

    def d_of(curves):
        return np.array([one(curves[e].mean(axis=0)) for e in range(n_eps)])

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


def collapse_residual(x, si_mean, d_c, x_onset: float, n_grid: int = 200) -> dict:
    """How well the seed-averaged SI curves fall on one curve when distance is scaled by d_c(ε).

    In:  x (nx,), si_mean (n_eps, nx), d_c (n_eps,) in x units, x_onset.
    Out: dict with u (n_grid,) = (x − x_onset)/d_c on a shared grid, curves (n_eps, n_grid) resampled onto it,
         and residual = rms over u and ε of (curve − mean over ε) divided by the rms of the mean curve.
    The grid runs from 0 to the largest u that every ε reaches inside the data, so no curve is extrapolated.
    Residual 0 means a perfect collapse (one self-similar shape); a fixed-width peak gives a larger value.
    """
    x = np.asarray(x, float)
    si_mean = np.asarray(si_mean, float)
    d_c = np.asarray(d_c, float)
    if not np.all(np.isfinite(d_c)):
        return {"u": np.array([]), "curves": np.empty((len(d_c), 0)), "residual": float("nan")}
    u_max = float(np.min((x[-1] - x_onset) / d_c))
    u = np.linspace(0.0, u_max, n_grid)
    curves = np.stack([np.interp(x_onset + u * d, x, si_mean[e]) for e, d in enumerate(d_c)])
    mean = curves.mean(axis=0)
    residual = float(np.sqrt(np.mean((curves - mean) ** 2)) / np.sqrt(np.mean(mean**2)))
    return {"u": u, "curves": curves, "residual": residual}


def bootstrap_ci(samples, stat=np.mean, n_boot: int = 10_000, seed: int = 0, level: float = 0.95):
    """Percentile bootstrap interval of stat(samples), resampling along axis 0. Out: (lo, hi)."""
    samples = np.asarray(samples)
    rng = np.random.default_rng(seed)
    n = samples.shape[0]
    values = np.array([stat(samples[rng.integers(0, n, n)]) for _ in range(n_boot)])
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return float(lo), float(hi)
