"""Case 2: echo with a real magnetic strip, kept B versus flipped B (needs the Phase 3 guard decision, see run-4.md).

    python scripts/field_sweep.py [--config configs/echo.toml] [--out runs/field/field_sweep.csv] [--dt-check]

For every beta in [field_sweep] and every seed: one forward leg, T_v, then two return legs from the same reversed state
(kept: +A, flipped: the same arrays negated). Also one clean (V = 0) run per beta. Resumable: finished rows stay in the CSV.
--dt-check reruns beta = 0.5 at dt/2 on the first [field_sweep] dt_check_seeds seeds and compares F_kept with the main run.
"""
import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from dirac.build import build_field_echo, front_limit  # noqa: E402
from dirac.config import load_config, save_params  # noqa: E402
from dirac.echo import AbsorberContactError, FrontGuard, run_echo_multi, single_valley_reversal  # noqa: E402

FIELDS = ["kind", "beta", "seed", "F_kept", "F_flipped", "one_minus_F_kept", "one_minus_F_flipped",
          "norm_forward", "norm_final_kept", "norm_final_flipped", "max_absorber_weight", "n_steps", "dt",
          "max_region_weight_kept"]


def one_run(cfg, kind, beta, seed):
    """Run the shared-forward kept/flipped echo for one (kind, beta, seed); returns a CSV row."""
    eps = 0.0 if kind == "clean" else cfg["disorder"]["eps"]
    s = build_field_echo(cfg, eps, seed, beta)
    guard = FrontGuard(s["guard_W"], s["grid"], front_limit(cfg, s["grid"]), cfg["echo"]["guard_quantile"])
    res = run_echo_multi(s["psi0"], s["forward"], {"kept": s["forward"], "flipped": s["flipped"]},
                         single_valley_reversal, s["n_steps"], guard, unguarded=("kept",))
    k, f = res["kept"], res["flipped"]
    return {"kind": kind, "beta": beta, "seed": seed, "F_kept": k.F, "F_flipped": f.F,
            "one_minus_F_kept": k.one_minus_F, "one_minus_F_flipped": f.one_minus_F, "norm_forward": k.norm_forward,
            "norm_final_kept": k.norm_final, "norm_final_flipped": f.norm_final,
            # strict legs (forward + flipped) vs the record-only kept leg: the kept value includes the reflected front (see echo.py)
            "max_absorber_weight": f.max_absorber_weight, "max_region_weight_kept": k.max_absorber_weight,
            "n_steps": k.n_steps, "dt": k.dt}


def read_rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "echo.toml"))
    parser.add_argument("--out", default=str(ROOT / "runs" / "field" / "field_sweep.csv"))
    parser.add_argument("--dt-check", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fs = cfg["field_sweep"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = [int(fs["base_seed"]) + i for i in range(int(fs["n_seeds"]))]

    if args.dt_check:
        half = copy.deepcopy(cfg)
        half["time"]["dt"] = cfg["time"]["dt"] / 2
        half["echo"]["travel"] = cfg["echo"]["travel"]  # same distance, twice the steps
        main_rows = {(r["kind"], float(r["beta"]), int(r["seed"])): float(r["F_kept"]) for r in read_rows(out)}
        diffs = []
        for seed in seeds[: int(fs["dt_check_seeds"])]:
            if ("disorder", 0.5, seed) not in main_rows:
                sys.exit(f"main sweep row (beta = 0.5, seed {seed}) missing; run the sweep first")
            row = one_run(half, "disorder", 0.5, seed)
            diffs.append(row["F_kept"] - main_rows[("disorder", 0.5, seed)])
            print(f"seed {seed}: F_kept(dt/2) - F_kept(dt) = {diffs[-1]:.3e}", flush=True)
        f_all = np.array([v for (k, b, s), v in main_rows.items() if k == "disorder" and b == 0.5])
        se = f_all.std(ddof=1) / np.sqrt(f_all.size)
        print(f"max |ΔF_kept| = {np.max(np.abs(diffs)):.3e}; seed-to-seed SE of F_kept at beta = 0.5: {se:.3e}")
        print("PASS" if np.max(np.abs(diffs)) < se else "FAIL: dt is too large at this field strength")
        return

    jobs = [("disorder", b, s) for b in fs["beta"] for s in seeds] + [("clean", b, 0) for b in fs["beta"]]
    done = {(r["kind"], float(r["beta"]), int(r["seed"])) for r in read_rows(out)}
    todo = [j for j in jobs if j not in done]
    if out.exists():  # migrate a CSV written before the kept-leg column existed; old rows get a blank (not recorded)
        old = read_rows(out)
        if old and "max_region_weight_kept" not in old[0]:
            with open(out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows({**r, "max_region_weight_kept": ""} for r in old)
    if not out.exists():
        save_params(out, cfg, {"note": "config of the field sweep in this directory"})
        with open(out, "w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writeheader()
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
    t0 = time.perf_counter()
    for i, (kind, beta, seed) in enumerate(todo, 1):
        try:
            row = one_run(cfg, kind, beta, seed)
        except AbsorberContactError as err:
            sys.exit(f"{kind} beta={beta} seed={seed}: {err}\nSee docs/results/run-3.md (guard decision) before changing anything.")
        with open(out, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writerow(row)
        print(f"[{i}/{len(todo)}] {kind} beta={beta} seed={seed}: 1-F kept {row['one_minus_F_kept']:.2e}, "
              f"flipped {row['one_minus_F_flipped']:.1e}; ~{(time.perf_counter() - t0) / i * (len(todo) - i) / 3600:.1f} h left",
              flush=True)
    print("sweep complete")


if __name__ == "__main__":
    main()
