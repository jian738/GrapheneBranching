"""Smoke tests for the figure functions on synthetic data (no propagation): they draw, save, and handle NaN d_c."""
import numpy as np
import pytest
from matplotlib.colors import to_hex

from dirac.build import branching_fields, grid_from_config
from dirac.diagnostics import branch_entropy, scintillation_index
from dirac.plotting import (ORDINAL_RAMP, SURFACE, diverging_cmap, ordinal_colors, plot_branching, plot_collapse,
                            plot_field_sweep, plot_onset, sequential_cmap)


def _synthetic_result(cfg, rng):
    g = grid_from_config(cfg)
    V = branching_fields(cfg, g, 0.1, 7)["V"]
    fluence = np.exp(rng.standard_normal(g.shape)) * (g.X < cfg["disorder"]["x_off"])
    return {"x": np.array(g.x), "y": np.array(g.y), "V": V, "fluence": fluence, "frames": {251: fluence},
            "si": scintillation_index(fluence), "entropy": branch_entropy(fluence), "dt": cfg["time"]["dt"],
            "eps": 0.1, "seed": 7}


def test_colormaps_and_ordinal_colors():
    assert to_hex(sequential_cmap()(0.0)) == SURFACE  # zero recedes into the surface
    assert to_hex(diverging_cmap()(0.5)) == "#f0efec"  # neutral gray midpoint, no hue
    assert ordinal_colors(5) == ORDINAL_RAMP
    assert ordinal_colors(2) == [ORDINAL_RAMP[0], ORDINAL_RAMP[-1]]
    with pytest.raises(ValueError):
        ordinal_colors(6)


@pytest.mark.parametrize("d_c", [10.0, float("nan")])
def test_plot_branching_draws_and_saves(quick_cfg, rng, tmp_path, d_c):
    fig = plot_branching(_synthetic_result(quick_cfg, rng), quick_cfg, d_c)
    out = tmp_path / "branching.png"
    fig.savefig(out)
    assert out.stat().st_size > 10_000
    assert len([ax for ax in fig.axes if ax.get_title(loc="left")]) == 5  # the style left-aligns titles


def test_plot_onset_draws_with_and_without_fit(quick_cfg, rng, tmp_path):
    x = np.linspace(0, 100, 200)
    eps = np.array([0.05, 0.1])
    si = 1 + rng.random((2, x.size))
    fit = {"d_c": np.array([30.0, 20.0]), "slope": -0.6, "intercept": 1.5, "ci95": (-0.8, -0.4)}
    plot_onset(x, si, eps, fit, quick_cfg).savefig(tmp_path / "onset.png")
    fit_nan = {"d_c": np.array([np.nan, 20.0]), "slope": np.nan, "intercept": np.nan, "ci95": (np.nan, np.nan)}
    plot_onset(x, si, eps, fit_nan, quick_cfg).savefig(tmp_path / "onset_nan.png")
    assert (tmp_path / "onset.png").stat().st_size > 10_000


def test_plot_collapse_draws_and_saves(quick_cfg, tmp_path):
    x0 = quick_cfg["disorder"]["x_on"]
    x = np.linspace(0, x0 + 300, 400)
    d_c = np.array([120.0, 80.0])
    si = np.stack([np.exp(-(((x - x0) / d - 1) / 0.4) ** 2) for d in d_c])
    plot_collapse(x, si, np.array([0.05, 0.1]), d_c, quick_cfg, 0.01).savefig(tmp_path / "collapse.png")
    assert (tmp_path / "collapse.png").stat().st_size > 5_000


def test_plot_field_sweep_draws_with_roundoff_and_nan(quick_cfg, rng, tmp_path):
    beta = np.array([0.01, 0.1, 0.5])
    kept = np.abs(rng.normal(0.01, 0.003, (3, 12))) * beta[:, None] ** 2
    flipped = rng.normal(0, 1e-13, (3, 12))  # round-off scale, with negative values
    plot_field_sweep(beta, kept, flipped, np.array([1e-4, np.nan, 2e-2]), quick_cfg).savefig(tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 5_000
