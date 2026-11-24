# Run 3: Phase 3, disorder-only echo (case 1) (code only so far)

Status: **code written, not run.** Branch `phase-3`, stacked on `phase-2`. Written while the Phase 2 onset sweep runs.
Blocked on your `single_valley_reversal` (derivation A4, `src/dirac/echo.py`).

## Results

Tests (`pytest tests/test_echo.py tests/test_reversal_stub.py`): 10 pass, 9 fail. All 9 failures are `NotImplementedError`
from the reversal stub (6 in `test_reversal_stub.py`, 3 echo tests). No echo number exists yet.

### A finding before any echo: the 1e-12 guard trips on the forward leg alone

Forward-only run of the production echo config (ε = 0.1, seed 1000, 1131 steps, nothing reversed), weight inside the
absorbing layers per step:

| Step | 1 | 20 | 100 | 500 | 1000 | 1131 | Max over the run |
|---|---|---|---|---|---|---|---|
| Weight | 3.7e-16 | 1.7e-16 | 9.8e-15 | 2.4e-17 | 3.4e-12 | 1.9e-11 | **6.2e-11** |

The weight appears late (after step ~500) and grows. With V = 0 it stays at ~1e-15, so it comes from the disorder. My
hypothesis, **not verified**: weight scattered backward (interband or large-angle) reaches the left layer, about 17 λ away.
A check that would settle it: split the layer weight into the left and right layers and into upper- and lower-cone parts.
The front itself is 17σ from the right layer at the reversal, so it is not the front.

Why it matters: the plan set the guard at 1e-12 so contact cannot hide inside the 1e-10 echo tolerance. The weight is
below 1e-10, so the absorbed fraction is probably below 1e-10, but "probably" is not measured. `configs/echo.toml` keeps
`guard_tol = 1e-12`, so `scripts/echo_disorder_only.py` will stop with a message. I did not loosen it.
Options for you to choose between: (a) set `guard_tol` to 1e-10 and report norm loss explicitly; (b) a longer left margin
(larger grid, ~2× cost); (c) shorter travel; (d) first run the diagnostic above.

### Your predictions (record before running the echo)

| # | Question | Prediction | Measured |
|---|---|---|---|
| 1 | 1 − F for the Strang echo (production config, 3 seeds) | | |
| 2 | 1 − F for the Lie–Trotter negative control (quick-grid test) | | |
| 3 | Does 1 − F grow with the number of steps, and how? | | |

## Walkthrough

- `echo.fidelity`: F = |⟨target|ψ⟩|², not normalized, so lost norm shows up as F < 1.
- `echo.AbsorberGuard`: observer, raises `AbsorberContactError` above `tol` and records the maximum weight.
- `echo.run_echo`: copies ψ0, passes copies to the reversal, checks both legs use the same dt and grid, and checks the
  guard at the start, after the reversal and after every step. The reversal target is `Θψ0`, not `ψ0`.
- `build.build_echo_setup`: one stepper object serves both legs, so H cannot differ between them (risk 4).
- `configs/echo.toml`: front σ = 1.5 λ at 17 λ, disorder from 22 λ, travel 36 λ per leg (a placeholder from the pilot).

## What works well

- The guard fires at launch if the front starts in the layer (test).
- Negative control without the reversal: F < 1e-6 (test, passes).

## Bugs

| # | File | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | tests/test_echo.py | Shifted a front by 5 λ and expected overlap < 1e-12 | Real overlap is exp(−d²/4σ²) = 1.5e-5 | Shift by half the box |
| 2 | tests/test_echo.py | Quick-grid front σ = 0.5 λ | k = 0 spinor discontinuity puts 1.2e-11 inside the layer at launch; σ = 0.6 λ gives 1.2e-15 | σ = 0.6 λ |
| 3 | tests/test_echo.py | Absorber on the quick grid | Weight reaches ~5e-11 in 5 steps because disorder overlaps the front tail | Quick-grid echo tests use W = 0; the guard is tested separately |

## Method improvements

- Measure where the layer weight comes from (see the finding above) before choosing a guard tolerance.
- Unvalidated thresholds that need your reversal to check: Lie–Trotter 1 − F > 1e-8, different-seed 1 − F > 1e-6.

## Suggested order of work

1. Write `single_valley_reversal`; run `pytest tests/test_reversal_stub.py` (6 tests).
2. Record predictions 1–3, then run `pytest tests/test_echo.py`.
3. Decide the guard question above, then `python scripts/echo_disorder_only.py` (≈ 20 s per seed, estimated from the benchmark).

## Changes made

| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Plan: guard tolerance 1e-12 with the echo config | The forward leg alone reaches 6e-11 | Left at 1e-12; reported, not loosened | Parameters change only with your decision |
