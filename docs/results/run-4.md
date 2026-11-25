# Run 4: Phase 4, real magnetic field (case 2) (code only so far)

Status: **code written, no sweep run.** Branch `phase-3` (Phase 4 code is stacked on it; I have not made a `phase-4` branch yet).
Blocked on your decision about the absorber (run-3.md): `scripts/field_sweep.py` stops at the guard while `strength = 0.3`.

## Results

Tests: 133 passed, 2 xfailed at the last full run (before the seam fix; the field, echo and plotting tests pass after it).
Quick-grid checks that use your `single_valley_reversal` all pass: flipped echo exact (|1 − F| < 1e-10), kept echo equals the
overlap of two forward runs (1e-10), and the clean kept echo equals ⟨σx⟩² (1e-10). So your derivation of the mirror result holds
on a real run, with one caveat: it needs ψ0 to be a σx eigenstate, which a narrow front (σ = 0.6 λ) is not to 2e-10.

No physics numbers yet; nothing in the sweep has been run.

### Your predictions (record before the sweep)

| # | Question | Prediction | Measured |
|---|---|---|---|
| 1 | Shape of 1 − F_kept against β (power law? slope?) | | |
| 2 | Disordered versus clean: is the echo more or less sensitive to B with disorder? | | |
| 3 | β at which 1 − F_kept first exceeds 1e-3 | | |

## Walkthrough

- `fields.strip_vector_potential`: Landau gauge, Ax = 0, Ay = b·∫profile (exact, tanh edges), reset to 0 inside the right layer.
  β = B w / k0, so b = β k0 / w. Strip 22–55 λ (disorder onset to the reversal centre + 2 edge widths), edge 2 λ.
- `build.build_field_echo`: the flipped stepper uses the **same arrays negated**, so no gauge phase can differ.
- `echo.run_echo_multi`: one forward leg shared by the kept and flipped returns; `run_echo` is its single-return case.
- `scripts/field_sweep.py` (resumable CSV, `--dt-check`), `scripts/plot_field_sweep.py`, `plotting.plot_field_sweep`.
- At n = 10¹² cm⁻² (my assumption: four-fold degenerate k0 = √(πn)), β = 0.5 over this strip is 0.05 T.

## What works well

- Each return leg is cheap to add: the sweep costs 3 legs per (β, seed), not 4.
- The ⟨σx⟩² known answer gives a check on the field plumbing with no disorder in the way.

## Bugs

| # | File | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | configs/echo.toml | Reset of Ay at 82 λ, width 1 λ | 1% of B·w left at the right edge, a jump at the x-FFT seam | 80.5 λ, width 0.7 λ; test added |
| 2 | tests/test_fields.py | Tolerances 1e-6 on tanh tails | The tails are ~1e-5 of B·w | Tolerances from the measured errors |

## Method improvements

- Run `--dt-check` (β = 0.5 at dt/2, 3 seeds) before trusting the kept curve at large β.
- Unvalidated bounds in the tests: kept 1 − F > 1e-4 and ⟨σx⟩² < 0.999 at β = 0.5 on the quick grid.

## Suggested order of work

1. Decide the absorber question (run-3.md).
2. Record predictions 1–3, then `python scripts/field_sweep.py` (est. 1–1.5 h: 104 runs × 3 legs × ~10 s; not measured).
3. `python scripts/field_sweep.py --dt-check`, then `python scripts/plot_field_sweep.py`.

## Changes made

| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Plan: `configs/field_sweep.toml` | A second copy of the geometry could drift from echo.toml | `[field]` and `[field_sweep]` sections in `configs/echo.toml` | One geometry for cases 1–4 |
| Plan: `run_echo` only | Kept and flipped would each redo the forward leg | `run_echo_multi` shares it | Half the forward cost |
