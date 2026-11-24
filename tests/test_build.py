"""Run assembly from configs. Tests marked ★ build a StrangStepper and so need the hand-written kinetic_step."""
from pathlib import Path

import numpy as np
import pytest

from dirac.build import (branching_fields, branching_steps, build_branching_run, grid_from_config,
                         run_branching, sweep_seeds)
from dirac.config import load_config
from dirac.grid import make_grid
from dirac.potentials import absorbing_layer, gaussian_random_potential, smooth_window_x

PRODUCTION = Path(__file__).resolve().parents[1] / "configs" / "branching.toml"


def test_grid_from_config(quick_cfg):
    g = grid_from_config(quick_cfg)
    ref = make_grid(quick_cfg["grid"]["nx"], quick_cfg["grid"]["ny"], quick_cfg["grid"]["dx"])
    assert g.shape == ref.shape and g.dx == ref.dx and np.array_equal(g.KX, ref.KX)


def test_sweep_seeds_are_consecutive(quick_cfg):
    assert sweep_seeds(quick_cfg) == [7, 8]


def test_branching_fields_are_windowed_potential_and_absorber(quick_cfg, grid):
    d, a = quick_cfg["disorder"], quick_cfg["absorber"]
    f = branching_fields(quick_cfg, grid, 0.1, 7)
    window = smooth_window_x(grid, d["x_on"], d["x_off"], d["ramp"])
    assert np.array_equal(f["V"], gaussian_random_potential(grid, d["xi"], 0.1, 7) * window)
    assert np.array_equal(f["W"], absorbing_layer(grid, a["width"], a["strength"]))
    assert np.all(f["V"][:, grid.x < d["x_on"]] == 0)  # clean launch region
    assert np.all(f["V"][f["W"] > 0] == 0)              # no disorder inside the absorber


def test_branching_fields_reject_disorder_inside_absorber(quick_cfg, grid):
    quick_cfg["disorder"]["x_on"] = 0.5 * quick_cfg["absorber"]["width"]
    with pytest.raises(ValueError, match="overlaps"):
        branching_fields(quick_cfg, grid, 0.1, 7)


def test_branching_steps(quick_cfg):
    n, snaps = branching_steps(quick_cfg)
    dt = quick_cfg["time"]["dt"]
    assert n == round(quick_cfg["run"]["duration"] / dt)
    assert snaps == [round(t / dt) for t in quick_cfg["run"]["snapshot"]] and snaps[-1] <= n
    quick_cfg["run"]["snapshot"] = [2 * quick_cfg["run"]["duration"]]
    with pytest.raises(ValueError):
        branching_steps(quick_cfg)


def test_production_config_is_consistent():
    """Checks configs/branching.toml without running it: odd grid, clean launch, window clear of absorbers,
    front 4σ from the left absorber, analysis window inside the disorder, sweep inside CLAUDE.md's ε range."""
    cfg = load_config(PRODUCTION)
    g = grid_from_config(cfg)
    lam = 2 * np.pi / cfg["physics"]["k0"]
    assert g.dx <= lam / 8
    f = branching_fields(cfg, g, cfg["disorder"]["eps"], cfg["disorder"]["seed"])  # raises on overlap
    assert np.isclose(np.sqrt(np.mean(f["V"][:, f["window"] == 1] ** 2)), cfg["disorder"]["eps"], rtol=0.2)
    front, a, d = cfg["front"], cfg["absorber"], cfg["disorder"]
    assert front["x0"] - a["width"] >= 4 * front["sigma_x"]
    assert d["x_on"] >= front["x0"] + 3 * front["sigma_x"]
    assert d["x_on"] < cfg["analysis"]["x_max"] <= d["x_off"] - 3 * front["sigma_x"]
    assert all(0.05 <= e <= 0.1 for e in cfg["sweep"]["eps"])
    n, snaps = branching_steps(cfg)
    assert abs(n * cfg["time"]["dt"] - (d["x_off"] - front["x0"])) < 1.0  # front centre ends at x_off


def test_build_branching_run_assembles_stepper(quick_cfg):  # ★ needs kinetic_step
    run = build_branching_run(quick_cfg, 0.1, 7)
    assert run["stepper"].dt == quick_cfg["time"]["dt"]
    assert np.array_equal(run["stepper"].V, run["fields"]["V"])
    assert run["psi0"].shape == (2,) + run["grid"].shape


def test_run_branching_outputs(quick_cfg):  # ★ needs kinetic_step
    out = run_branching(quick_cfg, 0.1, 7)
    nx = quick_cfg["grid"]["nx"]
    assert out["fluence"].shape == (quick_cfg["grid"]["ny"], nx) and np.all(out["fluence"] >= 0)
    assert out["si"].shape == (nx,) and out["entropy"].shape == (nx,)
    window = (out["x"] >= quick_cfg["disorder"]["x_on"]) & (out["x"] <= quick_cfg["analysis"]["x_max"])
    assert np.all(np.isfinite(out["si"][window]))
    assert out["final_norm"] <= 1 + 1e-10  # the absorber can only remove weight
    assert sorted(out["frames"]) == branching_steps(quick_cfg)[1]


def test_sweep_files_round_trip_and_report_missing(quick_cfg, tmp_path):
    from dirac.build import load_sweep, save_sweep_run, sweep_run_path

    x = np.linspace(0, 1, 7)
    for eps in quick_cfg["sweep"]["eps"]:
        for seed in sweep_seeds(quick_cfg)[:1]:  # write only the first seed
            save_sweep_run(sweep_run_path(tmp_path, eps, seed),
                           {"x": x, "si": eps * np.ones(7), "entropy": np.zeros(7), "eps": eps, "seed": seed,
                            "final_norm": 0.9, "runtime_s": 1.0})
    out = load_sweep(quick_cfg, tmp_path)
    assert out["si"].shape == (2, 2, 7)
    assert np.all(out["si"][1, 0] == 0.1) and np.all(np.isnan(out["si"][:, 1]))
    assert len(out["missing"]) == 2 and sweep_run_path(tmp_path, 0.05, 8).name == "eps0.0500_seed8.npz"
