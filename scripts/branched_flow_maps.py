"""One branched-flow run: maps of V, |ψ|² and fluence, plus SI(x) and the transverse entropy S(x).

Phase 2 step 1 is the pilot run at the weakest disorder (the default in configs/branching.toml), to check that
the SI peak falls inside the domain before the onset sweep is run. Needs the hand-written kinetic_step.

    python scripts/branched_flow_maps.py                          # pilot: ε and seed from [disorder]
    python scripts/branched_flow_maps.py --eps 0.1 --seed 1001    # explicit override, recorded in the params

Writes runs/branching/eps<ε>_seed<seed>.npz (raw arrays, gitignored) and
figures/run-2/branched_flow_eps<ε>_seed<seed>.png with its .params.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from dirac.build import run_branching  # noqa: E402
from dirac.config import load_config, save_params  # noqa: E402
from dirac.diagnostics import first_caustic_distance  # noqa: E402
from dirac.plotting import plot_branching  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "branching.toml"))
    parser.add_argument("--eps", type=float, default=None, help="override [disorder] eps")
    parser.add_argument("--seed", type=int, default=None, help="override [disorder] seed")
    parser.add_argument("--fig-dir", default=str(ROOT / "figures" / "run-2"))
    parser.add_argument("--raw-dir", default=str(ROOT / "runs" / "branching"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    eps = cfg["disorder"]["eps"] if args.eps is None else args.eps
    seed = cfg["disorder"]["seed"] if args.seed is None else args.seed
    if not 0.05 <= eps <= 0.1:
        print(f"NOTE: eps = {eps} is outside CLAUDE.md's [0.05, 0.1]; recorded in the params file.")

    lam = 2 * np.pi / cfg["physics"]["k0"]
    print(f"running eps = {eps}, seed = {seed} on {cfg['grid']['nx']} x {cfg['grid']['ny']} ...", flush=True)
    res = run_branching(cfg, eps, seed)
    an, d = cfg["analysis"], cfg["disorder"]
    d_c = first_caustic_distance(res["x"], res["si"], d["x_on"], an["smooth"], an["rel_height"], an["x_max"])

    tag = f"eps{eps:.4f}_seed{seed}"
    raw = Path(args.raw_dir) / f"{tag}.npz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw, x=res["x"], y=res["y"], V=res["V"], fluence=res["fluence"], si=res["si"],
                        entropy=res["entropy"], frame_steps=np.array(sorted(res["frames"])),
                        frames=np.array([res["frames"][k] for k in sorted(res["frames"])]))
    fig_path = Path(args.fig_dir) / f"branched_flow_{tag}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plot_branching(res, cfg, d_c).savefig(fig_path)
    extra = {"eps": eps, "seed": seed, "cli_override": args.eps is not None or args.seed is not None,
             "d_c_lam": d_c / lam, "final_norm": res["final_norm"], "runtime_s": res["runtime_s"],
             "n_steps": res["n_steps"], "raw_file": str(raw)}
    save_params(fig_path, cfg, extra)

    print(f"d_c = {d_c / lam:.1f} λ after disorder onset" if np.isfinite(d_c)
          else "d_c = NaN: no SI peak inside the analysis window (domain too short for this ε?)")
    print(f"max SI in window = {np.nanmax(res['si'][(res['x'] >= d['x_on']) & (res['x'] <= an['x_max'])]):.2f}")
    print(f"final norm = {res['final_norm']:.6f} (absorbed: {1 - res['final_norm']:.2e})")
    print(f"runtime = {res['runtime_s'] / 60:.1f} min for {res['n_steps']} steps")
    print(f"figure: {fig_path}\nraw:    {raw}")


if __name__ == "__main__":
    main()
