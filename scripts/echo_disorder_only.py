"""Case 1: disorder-only Loschmidt echo on the production echo config (needs your single_valley_reversal).

    python scripts/echo_disorder_only.py [--config configs/echo.toml] [--out figures/run-3/echo_disorder_only.csv]

For each seed: forward leg, T_v, backward leg with the SAME stepper, F = |<T_v psi0 | psi_final>|². Expect 1 − F at round-off.
Stops with a message if the absorber guard trips (the echo would not be reversible). Writes a CSV and its .params.json.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from dirac.build import build_echo_setup, front_limit  # noqa: E402
from dirac.config import load_config, save_params  # noqa: E402
from dirac.echo import AbsorberContactError, FrontGuard, run_echo, single_valley_reversal  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "echo.toml"))
    parser.add_argument("--out", default=str(ROOT / "figures" / "run-3" / "echo_disorder_only.csv"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    e = cfg["echo"]
    seeds = [int(e["base_seed"]) + i for i in range(int(e["n_seeds"]))]
    rows = []
    for seed in seeds:
        setup = build_echo_setup(cfg, cfg["disorder"]["eps"], seed)
        guard = FrontGuard(setup["guard_W"], setup["grid"], front_limit(cfg, setup["grid"]), e["guard_quantile"])
        try:
            res = run_echo(setup["psi0"], setup["stepper"], setup["stepper"], single_valley_reversal,
                           setup["n_steps"], guard)
        except AbsorberContactError as err:
            sys.exit(f"seed {seed}: {err}\nlargest weight seen so far: {guard.max_weight:.2e}. "
                     "Weight reached the right edge region; see docs/results/run-3.md before changing any parameter.")
        rows.append({"seed": seed, "F": res.F, "one_minus_F": res.one_minus_F, "norm_forward": res.norm_forward,
                     "norm_final": res.norm_final, "max_absorber_weight": res.max_absorber_weight,
                     "n_steps": res.n_steps})
        print(f"seed {seed}: 1 - F = {res.one_minus_F:.3e}, norm {res.norm_final:.12f}, "
              f"max absorber weight {res.max_absorber_weight:.2e}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_params(out, cfg, {"seeds": seeds, "eps": cfg["disorder"]["eps"]})
    print(f"table: {out}")


if __name__ == "__main__":
    main()
