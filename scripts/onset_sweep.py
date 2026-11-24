"""Onset sweep: SI(x) and S(x) for every ε in [sweep] and every seed, one small .npz per run.

Resumable: runs whose file exists are skipped, so an interrupted overnight sweep continues where it stopped.
Refuses to resume into a directory made with a different config (that would mix runs). Needs kinetic_step.

    python scripts/onset_sweep.py [--config configs/branching.toml] [--out runs/onset]

Then: python scripts/plot_onset.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from dirac.build import run_branching, save_sweep_run, sweep_run_path, sweep_seeds  # noqa: E402
from dirac.config import load_config, save_params  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "branching.toml"))
    parser.add_argument("--out", default=str(ROOT / "runs" / "onset"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = out / "sweep.params.json"
    comparable = {k: v for k, v in cfg.items() if k != "_source"}
    if record.exists():
        previous = {k: v for k, v in json.loads(record.read_text())["config"].items() if k != "_source"}
        if json.loads(json.dumps(comparable)) != previous:
            sys.exit(f"{record} was written with a different config; use a new --out directory.")
    else:
        save_params(out / "sweep", cfg, {"note": "config of the onset sweep in this directory"})

    jobs = [(eps, seed) for eps in cfg["sweep"]["eps"] for seed in sweep_seeds(cfg)]
    todo = [(e, s) for e, s in jobs if not sweep_run_path(out, e, s).exists()]
    print(f"{len(jobs)} runs in the sweep, {len(jobs) - len(todo)} already done, {len(todo)} to go", flush=True)
    t_start = time.perf_counter()
    for i, (eps, seed) in enumerate(todo, start=1):
        res = run_branching(cfg, eps, seed)
        save_sweep_run(sweep_run_path(out, eps, seed), res)
        per_run = (time.perf_counter() - t_start) / i
        print(f"[{i}/{len(todo)}] eps={eps} seed={seed}: {res['runtime_s'] / 60:.1f} min, "
              f"norm {res['final_norm']:.4f}; about {per_run * (len(todo) - i) / 3600:.1f} h left", flush=True)
    print("sweep complete")


if __name__ == "__main__":
    main()
