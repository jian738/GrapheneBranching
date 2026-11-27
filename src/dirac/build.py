"""Assemble runs from a config: one source of truth for the geometry shared by every script and test.

Config sections used: [physics] k0; [grid] nx, ny, dx; [time] dt; [front] x0, sigma_x; [disorder] xi, eps, seed,
x_on, x_off, ramp; [absorber] width, strength; [run] duration, snapshot; [sweep] base_seed, n_seeds.
Lengths and times are in code units after load_config (v_F = 1, so a time equals the distance travelled).
"""
from __future__ import annotations

import time

import numpy as np

from .diagnostics import DensitySnapshots, FluenceAccumulator, branch_entropy, scintillation_index
from .grid import Grid, make_grid, norm2
from .fields import beta_to_b, strip_vector_potential
from .potentials import absorbing_layer, gaussian_random_potential, smooth_window_x
from .propagate import StrangStepper, propagate
from .states import gaussian_front


def grid_from_config(cfg: dict) -> Grid:
    """Grid from [grid] nx, ny, dx."""
    g = cfg["grid"]
    return make_grid(g["nx"], g["ny"], g["dx"])


def sweep_seeds(cfg: dict) -> list[int]:
    """Disorder seeds base_seed, base_seed + 1, ... from [sweep]; the same list is used at every ε."""
    s = cfg["sweep"]
    return [int(s["base_seed"]) + i for i in range(int(s["n_seeds"]))]


def branching_fields(cfg: dict, g: Grid, eps: float, seed: int) -> dict:
    """Potential, absorber and disorder window for one realization.

    Out: dict with V (ny, nx) = random potential with V_rms = eps·E (E = v_F k0) times the x-window,
         W (ny, nx) absorber, window (nx,).
    Raises ValueError if the disorder window overlaps an absorbing layer (absorption breaks reversibility and
    disorder inside the layer would make the layer reflect).
    """
    d, a = cfg["disorder"], cfg["absorber"]
    x_start, x_end = g.x[0] + a["width"], g.x[0] + g.Lx - a["width"]
    if d["x_on"] < x_start or d["x_off"] > x_end:
        raise ValueError(f"disorder window [{d['x_on']:.1f}, {d['x_off']:.1f}] overlaps the absorbers "
                         f"(free region [{x_start:.1f}, {x_end:.1f}])")
    energy = cfg["physics"]["k0"]  # E = v_F k0 with v_F = 1
    window = smooth_window_x(g, d["x_on"], d["x_off"], d["ramp"])
    # eps = 0 is the clean control (no disorder): the random potential cannot be rescaled to rms 0
    V = np.zeros(g.shape) if eps == 0 else gaussian_random_potential(g, d["xi"], eps * energy, seed) * window
    W = absorbing_layer(g, a["width"], a["strength"])
    return {"V": V, "W": W, "window": window}


def branching_steps(cfg: dict) -> tuple[int, list[int]]:
    """Number of steps for [run] duration and the step numbers of the [run] snapshot times."""
    dt = cfg["time"]["dt"]
    n_steps = int(round(cfg["run"]["duration"] / dt))
    snapshots = [int(round(t / dt)) for t in cfg["run"].get("snapshot", [])]
    if any(s < 1 or s > n_steps for s in snapshots):
        raise ValueError("snapshot times must lie within the run duration")
    return n_steps, snapshots


def build_branching_run(cfg: dict, eps: float, seed: int) -> dict:
    """Grid, fields, initial front and stepper for one branching run. Needs the hand-written kinetic_step."""
    g = grid_from_config(cfg)
    fields = branching_fields(cfg, g, eps, seed)
    f = cfg["front"]
    psi0 = gaussian_front(g, f["x0"], f["sigma_x"], cfg["physics"]["k0"])
    stepper = StrangStepper(g, fields["V"], 0.0, 0.0, fields["W"], cfg["time"]["dt"])
    n_steps, snapshots = branching_steps(cfg)
    return {"grid": g, "fields": fields, "psi0": psi0, "stepper": stepper, "n_steps": n_steps,
            "snapshot_steps": snapshots}


def run_branching(cfg: dict, eps: float, seed: int) -> dict:
    """Propagate the front through one disorder realization and measure the flow.

    Out: dict with x, y, V, fluence (ny, nx), frames {step: |ψ|²}, si (nx,) and entropy (nx,) of the fluence
         across y, n_steps, dt, final_norm, runtime_s, eps, seed.
    """
    run = build_branching_run(cfg, eps, seed)
    g, dt = run["grid"], cfg["time"]["dt"]
    fluence = FluenceAccumulator(g, dt)
    frames = DensitySnapshots(run["snapshot_steps"])
    t0 = time.perf_counter()
    psi = propagate(run["psi0"], run["stepper"], run["n_steps"], observers=[fluence, frames])
    runtime = time.perf_counter() - t0
    return {
        "x": np.array(g.x), "y": np.array(g.y), "V": run["fields"]["V"],
        "fluence": fluence.fluence, "frames": frames.frames,
        "si": scintillation_index(fluence.fluence), "entropy": branch_entropy(fluence.fluence),
        "n_steps": run["n_steps"], "dt": dt, "final_norm": norm2(psi, g), "runtime_s": runtime,
        "eps": float(eps), "seed": int(seed),
    }


# --- onset-sweep files (one small .npz per (ε, seed), so a multi-hour sweep can resume) ---------------------------

def sweep_run_path(out_dir, eps: float, seed: int):
    """File name of one sweep run: <out_dir>/eps<ε to 4 decimals>_seed<seed>.npz."""
    from pathlib import Path

    return Path(out_dir) / f"eps{eps:.4f}_seed{int(seed)}.npz"


def save_sweep_run(path, result: dict) -> None:
    """Save the 1D outputs of run_branching (x, si, entropy, eps, seed, final_norm, runtime_s) to `path`."""
    np.savez(path, x=result["x"], si=result["si"], entropy=result["entropy"], eps=result["eps"],
             seed=result["seed"], final_norm=result["final_norm"], runtime_s=result["runtime_s"])


def load_sweep(cfg: dict, runs_dir) -> dict:
    """Collect a sweep in config order. Out: dict with x, si and entropy of shape (n_eps, n_seeds, nx),
    eps, seeds, final_norm (n_eps, n_seeds), and missing (list of absent files; arrays are NaN there)."""
    eps_list, seeds = list(cfg["sweep"]["eps"]), sweep_seeds(cfg)
    x, si, ent, norms, missing = None, None, None, None, []
    for e, eps in enumerate(eps_list):
        for s, seed in enumerate(seeds):
            path = sweep_run_path(runs_dir, eps, seed)
            if not path.exists():
                missing.append(str(path))
                continue
            with np.load(path) as f:
                if x is None:
                    x = f["x"]
                    shape = (len(eps_list), len(seeds), x.size)
                    si, ent, norms = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape[:2], np.nan)
                si[e, s], ent[e, s], norms[e, s] = f["si"], f["entropy"], f["final_norm"]
    return {"x": x, "si": si, "entropy": ent, "eps": np.array(eps_list), "seeds": seeds, "final_norm": norms,
            "missing": missing}


def right_edge_region(cfg: dict, g: Grid) -> np.ndarray:
    """(ny, nx) array, > 0 only in the right edge layer: the region the echo guard watches when the absorber is off.

    Why only the right: with strength 0 the evolution is unitary and the echo is exact wherever weight goes, so weight
    that wraps around the periodic box (backscatter leaves through the left edge) does no harm. The right edge is
    different: the field strip's Ay is reset to 0 there (a spurious opposite flux), so weight arriving there would feel
    a field the experiment does not have.
    """
    layer = absorbing_layer(g, cfg["absorber"]["width"], 1.0)  # geometry only, unit strength
    return np.where(g.X >= g.x[0] + g.Lx / 2, layer, 0.0)


def front_limit(cfg: dict, g: Grid) -> float:
    """x (code units) where the front-position guard trips: the start of the right-edge region minus
    [echo] guard_margin_sigmas front widths. The margin keeps the front's own Gaussian tail (e^{-32} at 8σ) out of the region."""
    region_start = float(g.X[right_edge_region(cfg, g) > 0].min())
    return region_start - cfg["echo"]["guard_margin_sigmas"] * cfg["front"]["sigma_x_lam"] * 2 * np.pi / cfg["physics"]["k0"]


def echo_steps(cfg: dict) -> int:
    """Steps per leg for [echo] travel: the front covers `travel` (code units) at speed 1, so n = round(travel/dt)."""
    return int(round(cfg["echo"]["travel"] / cfg["time"]["dt"]))


def build_echo_setup(cfg: dict, eps: float, seed: int) -> dict:
    """Everything one disorder-only echo needs from a config: grid, start state, stepper, absorber and step count.

    Out: dict with grid, psi0 (plane front), stepper (the SAME object serves both legs, so H cannot differ between
    them), W (absorber), n_steps. Needs the hand-written kinetic_step.
    """
    g = grid_from_config(cfg)
    f = cfg["front"]
    fields = branching_fields(cfg, g, eps, seed)
    psi0 = gaussian_front(g, f["x0"], f["sigma_x"], cfg["physics"]["k0"])
    stepper = StrangStepper(g, fields["V"], 0.0, 0.0, fields["W"], cfg["time"]["dt"])
    return {"grid": g, "psi0": psi0, "stepper": stepper, "W": fields["W"],
            "guard_W": right_edge_region(cfg, g), "n_steps": echo_steps(cfg)}


def build_field_echo(cfg: dict, eps: float, seed: int, beta: float) -> dict:
    """Disorder (or clean, eps = 0) echo with a magnetic strip of strength beta = B w / k0, from [field] in the config.

    Out: dict with grid, psi0, forward (the strip +A), flipped (the SAME arrays negated: −Ax, −Ay, so no gauge phase can
    differ between the legs), W, n_steps, b (code units), width. Using `forward` again on the return leg is the "kept" echo.
    """
    f = cfg["field"]
    g = grid_from_config(cfg)
    fields = branching_fields(cfg, g, eps, seed)
    width = f["x2"] - f["x1"]
    b = beta_to_b(beta, width, cfg["physics"]["k0"])
    Ax, Ay = strip_vector_potential(g, b, f["x1"], f["x2"], f["edge"], f["x_reset"], f["reset_w"])
    dt = cfg["time"]["dt"]
    fr = cfg["front"]
    return {"grid": g, "psi0": gaussian_front(g, fr["x0"], fr["sigma_x"], cfg["physics"]["k0"]),
            "forward": StrangStepper(g, fields["V"], Ax, Ay, fields["W"], dt),
            "flipped": StrangStepper(g, fields["V"], -Ax, -Ay, fields["W"], dt),
            "W": fields["W"], "guard_W": right_edge_region(cfg, g), "n_steps": echo_steps(cfg), "b": b,
            "width": width}
