"""Figure for the field sweep: 1 − F against β, kept versus flipped versus clean.

    python scripts/plot_field_sweep.py [--config configs/echo.toml] [--csv runs/field/field_sweep.csv]
                                       [--out figures/run-4/field_sweep.png]
Reads the sweep CSV, drops β = 0 from the log axis (and prints its values instead), and writes the figure, its
.params.json (with the round-off summary of the flipped echo) and a per-β summary CSV.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from dirac.config import load_config, save_params  # noqa: E402
from dirac.plotting import plot_field_sweep  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "echo.toml"))
    parser.add_argument("--csv", default=str(ROOT / "runs" / "field" / "field_sweep.csv"))
    parser.add_argument("--out", default=str(ROOT / "figures" / "run-4" / "field_sweep.png"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    with open(args.csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    betas = sorted({float(r["beta"]) for r in rows if r["kind"] == "disorder"})
    kept = [[float(r["one_minus_F_kept"]) for r in rows if r["kind"] == "disorder" and float(r["beta"]) == b] for b in betas]
    flip = [[float(r["one_minus_F_flipped"]) for r in rows if r["kind"] == "disorder" and float(r["beta"]) == b] for b in betas]
    clean = [next((float(r["one_minus_F_kept"]) for r in rows if r["kind"] == "clean" and float(r["beta"]) == b), np.nan)
             for b in betas]
    n = {len(k) for k in kept}
    if len(n) != 1:
        sys.exit(f"unequal seed counts per beta: {sorted(n)}; finish field_sweep.py first")
    kept, flip, clean, betas = np.array(kept), np.array(flip), np.array(clean), np.array(betas)
    pos = betas > 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_field_sweep(betas[pos], kept[pos], flip[pos], clean[pos], cfg).savefig(out)
    save_params(out, cfg, {"beta": betas, "n_seeds": kept.shape[1], "csv": args.csv,
                           "max_abs_one_minus_F_flipped": float(np.max(np.abs(flip))),
                           "kept_beta0_max_abs": float(np.max(np.abs(kept[~pos]))) if (~pos).any() else None})
    summary = out.with_name(out.stem + "_summary.csv")
    np.savetxt(summary, np.column_stack([betas, kept.mean(1), kept.std(1, ddof=1) / np.sqrt(kept.shape[1]),
                                         np.abs(flip).max(1), clean]), delimiter=",", comments="", fmt="%.6g",
               header="beta,mean_1mF_kept,se_1mF_kept,max_abs_1mF_flipped,1mF_kept_clean")
    print(f"max |1 - F| flipped over all runs: {np.max(np.abs(flip)):.2e} (criterion 1e-10)")
    print(f"figure: {out}\nsummary: {summary}")


if __name__ == "__main__":
    main()
