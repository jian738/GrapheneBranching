"""Fit the branching-onset exponent from an onset sweep and draw the figure.

    python scripts/plot_onset.py [--config configs/branching.toml] [--runs runs/onset]
                                 [--out figures/run-2/onset.png]

d_c(ε) = first peak of the seed-averaged SI(x); slope of log d_c vs log ε by least squares; 95% CI by bootstrap
over seeds, resampled jointly across ε. Consistent with Kaplan / Mattheakis et al. if the CI contains −2/3.
Writes the figure, its .params.json (fit results included) and a CSV of d_c per ε next to it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from dirac.build import load_sweep  # noqa: E402
from dirac.config import load_config, save_params  # noqa: E402
from dirac.diagnostics import collapse_residual, onset_exponent  # noqa: E402
from dirac.plotting import plot_collapse, plot_onset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "branching.toml"))
    parser.add_argument("--runs", default=str(ROOT / "runs" / "onset"))
    parser.add_argument("--out", default=str(ROOT / "figures" / "run-2" / "onset.png"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    sweep = load_sweep(cfg, args.runs)
    if sweep["missing"]:
        sys.exit(f"{len(sweep['missing'])} sweep runs missing, e.g. {sweep['missing'][0]}; finish onset_sweep.py")
    an, d = cfg["analysis"], cfg["disorder"]
    def run(method):
        return onset_exponent(sweep["x"], sweep["si"], sweep["eps"], d["x_on"], an["smooth"], an["rel_height"],
                              an["x_max"], an["n_boot"], an["boot_seed"], method=method,
                              edge_frac=an.get("edge_frac", 0.5))

    primary = an.get("estimator", "peak")  # chosen and recorded before any sweep was seen
    fit = run(primary)
    other = run("peak" if primary == "edge" else "edge")  # secondary: reported, never swapped in after the fact
    si_mean = np.nanmean(sweep["si"], axis=1)
    coll = collapse_residual(sweep["x"], si_mean, fit["d_c"], d["x_on"])["residual"]
    lam = 2 * np.pi / cfg["physics"]["k0"]
    lo, hi = fit["ci95"]
    consistent = bool(lo <= -2 / 3 <= hi)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_onset(sweep["x"], si_mean, sweep["eps"], fit, cfg).savefig(out)
    coll_out = out.with_name(out.stem + "_collapse.png")
    plot_collapse(sweep["x"], si_mean, sweep["eps"], fit["d_c"], cfg, coll).savefig(coll_out)
    extra = {"estimator": primary, "collapse_residual": coll, "secondary_slope": other["slope"],
             "secondary_ci95": other["ci95"], "slope": fit["slope"], "ci95": fit["ci95"], "n_boot_valid": fit["n_boot_valid"],
             "d_c_lam": fit["d_c"] / lam, "eps": sweep["eps"], "seeds": sweep["seeds"],
             "ci_contains_minus_two_thirds": consistent, "runs_dir": args.runs}
    save_params(out, cfg, extra)
    csv = out.with_name(out.stem + "_dc.csv")
    np.savetxt(csv, np.column_stack([sweep["eps"], fit["d_c"] / lam]), delimiter=",",
               header="eps,d_c_over_lambda", comments="", fmt="%.6g")

    for ep, dc in zip(sweep["eps"], fit["d_c"] / lam):
        print(f"eps = {ep:<6g} d_c = {dc:.1f} λ")
    print(f"estimator = {primary}; collapse residual = {coll:.3f} (synthetic: scaling < 0.03, fixed-width > 0.06)")
    print(f"secondary ({'peak' if primary == 'edge' else 'edge'}): slope = {other['slope']:.3f}, "
          f"95% CI [{other['ci95'][0]:.3f}, {other['ci95'][1]:.3f}]")
    print(f"slope = {fit['slope']:.3f}, 95% CI [{lo:.3f}, {hi:.3f}] "
          f"({fit['n_boot_valid']}/{an['n_boot']} valid resamples)")
    print("CI contains -2/3: consistent with Kaplan / Mattheakis et al." if consistent
          else "CI excludes -2/3: NOT consistent; report it, do not tune (see plan, Phase 2)")
    print(f"figure: {out}\ncollapse: {coll_out}\ncsv:    {csv}")


if __name__ == "__main__":
    main()
