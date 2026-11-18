"""Time the one-off setup and one Strang step on the grids planned for each phase; print a markdown table.

Needs the hand-written kinetic_step (it builds real StrangSteppers).
    python scripts/benchmark.py              # the three planned grids
    python scripts/benchmark.py --steps 20   # fewer timed steps
Memory is the peak of allocations seen by tracemalloc (numpy arrays are counted; scipy's internal FFT
buffers are not), so treat it as a lower bound.
"""
import argparse
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from dirac.config import load_config  # noqa: E402
from dirac.grid import make_grid  # noqa: E402
from dirac.propagate import StrangStepper  # noqa: E402
from dirac.states import gaussian_front  # noqa: E402

# (label, nx, ny, steps in one planned run) from the plan's laptop budget. Grid spacing and dt come from
# configs/quick.toml so the timing uses the same resolution as the physics runs (dx = λ/8, dt = 0.2).
PLANNED = [
    ("quick (tests)", 135, 135, 1000),
    ("echo leg (Ph 3-5)", 675, 243, 1900),
    ("branching, eps=0.05", 1215, 405, 4200),
]


def bench(nx: int, ny: int, dx: float, k0: float, dt: float, n_steps: int) -> dict:
    """Build a stepper with nonzero V and A on an nx × ny grid and time it.

    Out: dict with setup_s, ms_per_step (median of n_steps timed steps after 3 warm-up steps), peak_MB,
    bytes_per_point. V and A are random only so the position step is a full 2×2 matrix (timing, not physics).
    """
    g = make_grid(nx, ny, dx)
    rng = np.random.default_rng(0)
    V = 0.1 * rng.standard_normal(g.shape)
    Ay = 0.05 * rng.standard_normal(g.shape)
    tracemalloc.start()
    t0 = time.perf_counter()
    stepper = StrangStepper(g, V, 0.0, Ay, 0.0, dt)
    setup_s = time.perf_counter() - t0
    psi = gaussian_front(g, g.Lx / 4, 3 * 2 * np.pi / k0, k0)
    for _ in range(3):
        psi = stepper.step(psi)
    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        psi = stepper.step(psi)
        times.append(time.perf_counter() - t0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "setup_s": setup_s,
        "ms_per_step": 1e3 * float(np.median(times)),
        "peak_MB": peak / 2**20,
        "bytes_per_point": peak / (nx * ny),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=50, help="number of timed steps per grid")
    parser.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    dx, k0, dt = cfg["grid"]["dx"], cfg["physics"]["k0"], cfg["time"]["dt"]
    print(f"dx = {dx:.4f} (λ/{2 * np.pi / k0 / dx:.0f}), dt = {dt}, timed steps = {args.steps}\n")
    print("| Grid | nx × ny | setup (s) | ms/step | one planned run | peak MB | B/point |")
    print("|---|---|---|---|---|---|---|")
    for label, nx, ny, planned_steps in PLANNED:
        r = bench(nx, ny, dx, k0, dt, args.steps)
        run_min = r["ms_per_step"] * planned_steps / 6e4
        print(f"| {label} | {nx} × {ny} | {r['setup_s']:.2f} | {r['ms_per_step']:.1f} | "
              f"{run_min:.1f} min ({planned_steps} steps) | {r['peak_MB']:.0f} | {r['bytes_per_point']:.0f} |")


if __name__ == "__main__":
    main()
