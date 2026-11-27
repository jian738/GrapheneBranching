# Run 4: Phase 4, real magnetic field (case 2) (sweep run 2026-11-26)

Status (corrected 2026-11-26; the original said "code written, no sweep run"): sweep complete (130 runs), `--dt-check` passed.
Branch `phase-3`, since renamed `main` outside this session. Not signed off: no `v4` tag.

## In plain words: if we leave the magnetic field the way it was while rewinding the film, how badly does the echo fail?

### The question
Last time, with no field, running the electron's film backwards returned it exactly. Now a strip of magnetic field sits across the electron's path. A magnetic field is not undone by simply reversing time: you also have to reverse the field. So we run the return trip two ways, once leaving the field as it was ("kept") and once flipping it ("flipped"), and measure how far F falls below 1. Predicted: flipped returns exactly; kept fails, with the loss growing like the field strength squared at first.

### The idea
Rewind a film of a boat crossing a river with a steady side wind. If you rewind the boat but leave the wind on, the boat does not retrace its path. If you reverse the wind too, it does. In a river full of rocks, a small push off course gets magnified, so the error is larger.

### How we did it
1. Use the same random landscape and flat-fronted wave as case 1, with a field strip over the path (field strength β, from 0.0003 to 0.5).
2. Run forward once and apply your hand-written time reversal.
3. Run back twice from that same state: with the field kept, and with the field negated (the same numbers with the sign flipped).
4. Repeat for 10 field strengths and 12 landscapes each, plus one run per field strength with no landscape at all (130 runs).
5. Report 1 − F with 95% intervals over landscapes.

### How we know the code is right
- Flipped must give F = 1. It does to 2e-12 over all 130 runs, against a 1e-10 line fixed in the plan. This is a code check, since the flip is exact by construction.
- A known answer with no landscape: kept F equals the square of the wave's σx average (a result you derived). It matched to 1e-10 on the small test grid, and it needs the wave front to be wide enough.
- Kept echo equals the overlap of two forward runs, to 1e-10, which checks the plumbing independently.
- Halving the time step at β = 0.5 on 3 landscapes changed F_kept by at most 4.5e-5, against a seed-to-seed spread of 1.3e-3. Pass.
- Error bars: 12 landscapes per field strength, 95% bootstrap bands, plotted. We have not checked them against an independent estimate.

### What we found
At small fields, 1 − F_kept grows as the field squared (slope 2.0 over β = 0.0003 to 0.003) and then saturates near 1 by β = 0.1. With the landscape it is about 2500 times larger than without it at small β: 1.93e-4 against 7.7e-8 at β = 0.0003. Your prediction was 2 to 10 times, so the landscape matters far more than you expected. The disordered echo falls below F = 0.999 at about β = 7e-4 (interpolated), against about 3.4e-2 with no landscape. Caveats: part of the front reflects off the strip when the field is kept. Weight reaching the box edge on the kept leg is 3.6e-4 of 1 − F at small β, 3% at β = 0.2 and 11% at β = 0.5. We think this changes F only at second order, but we have not tested it. The field's tesla value rests on my assumed electron density.

### Why it matters
This is the first real test of whether time reversal survives a real field, which is why the flip works and the kept version does not. It is like activity cliffs in drug discovery: in a rugged landscape a small perturbation changes the outcome far more than in a smooth one.

## Results

**Sweep (2026-11-26):** 10 field strengths β = B w / k0, 12 seeds (1000–1011) each in the disordered case, plus 1 clean (V = 0) run per β: 130 runs.
Tests at the last full run: 143 passed, 2 xfailed. Quick-grid checks that use your `single_valley_reversal` all pass: flipped echo exact
(|1 − F| < 1e-10), kept echo equals the overlap of two forward runs (1e-10), and the clean kept echo equals ⟨σx⟩² (1e-10). Your mirror
derivation holds on a real run, with one caveat: it needs ψ0 to be a σx eigenstate, which a narrow front (σ = 0.6 λ) is not to 2e-10.

| β | mean 1 − F, kept, disorder | SE (12 seeds) | max \|1 − F\|, flipped | 1 − F, kept, clean |
|---|---|---|---|---|
| 0 | 3.50e-13 | 1.0e-14 | 4.0e-13 | 2.1e-13 |
| 0.0003 | 1.93e-4 | 3.4e-5 | 2.0e-12 | 7.7e-8 |
| 0.001 | 2.14e-3 | 3.7e-4 | 2.0e-12 | 8.5e-7 |
| 0.003 | 1.91e-2 | 3.3e-3 | 2.0e-12 | 7.7e-6 |
| 0.01 | 0.191 | 3.1e-2 | 2.0e-12 | 8.5e-5 |
| 0.03 | 0.773 | 7.8e-2 | 2.0e-12 | 7.7e-4 |
| 0.1 | 0.955 | 9.7e-3 | 2.0e-12 | 8.5e-3 |
| 0.2 | 0.983 | 5.7e-3 | 2.0e-12 | 3.4e-2 |
| 0.3 | 0.987 | 6.1e-3 | 2.0e-12 | 7.5e-2 |
| 0.5 | 0.995 | 1.3e-3 | 1.9e-12 | 0.201 |

Source: `figures/run-4/field_sweep_summary.csv`. Per-seed values are in `runs/field/field_sweep.csv` (gitignored raw run).

- **Acceptance:** flipped max |1 − F| = 1.98e-12 over all runs (criterion 1e-10): pass. dt check at β = 0.5 (3 seeds): max |ΔF_kept| = 4.5e-5 against SE 1.3e-3: pass.
- **What would count as disagreement:** flipped above 1e-10 (a bug in fields or echo): not seen. Clean kept differing from ⟨σx⟩²: not seen on the quick grid. dt check failing: not seen.
- **Seed scatter is large at small β:** at β = 0.0003 per-seed 1 − F runs from 2.2e-5 to 3.5e-4, so the mean's SE is 17% of the mean.
- **Contamination bound from the kept leg's edge weight** (max over seeds, relative to the mean 1 − F): 3.6e-4 at β = 0.0003 to 0.003, 9.0e-4 at 0.03, 8.1e-3 at 0.1, 3.0e-2 at 0.2, 6.1e-2 at 0.3, 0.11 at 0.5. It is an upper bound on weight touching the field reset, not a measured effect on F.
- The forward and flipped legs' region weight peaked at 1.25e-7 over all runs (my extrapolation from β ≤ 0.2 was about 1e-7).
- At n = 10¹² cm⁻² (my assumption: four-fold degenerate k0 = √(πn)), β = 0.5 over this strip is 0.05 T.

![Echo fidelity loss against field strength](run-4-figures/field_sweep.png)

*Figure 1. 1 − F against β = B w / k0 (strip width over cyclotron radius), log–log, ε = 0.1. Blue: field kept, mean of 12 seeds with a 95% bootstrap band; it rises with slope 2 and saturates near 1 by β ≈ 0.1. Grey dashed: field kept, no landscape (single run per β), about 2500 times lower at small β, slope 2 up to β = 0.3. Black squares: field flipped, |1 − F|, at about 2e-12 for every β, on the round-off floor and under the 1e-10 line. Known layout flaw: the legend overlaps the flipped curve in the lower right.*

### Your predictions (record before the sweep)

| # | Question | Prediction | Measured |
|---|---|---|---|
| 1 | Shape of 1 − F_kept against β (power law? slope?) | A power law with slope 2 on a log–log plot at small β (1 − F ∝ β²), because the amplitude error is linear in β and the fidelity loss is its square. At larger β it rolls over and saturates toward 1, so it is not a power law over the whole range. | **Slope 2 at small β:** local log–log slope 2.0 (β 0.0003→0.001), 1.99 (0.001→0.003), 1.91 (0.003→0.01); then 1.27, 0.18, 0.04 as it saturates near 1 (1 − F = 0.955 at β = 0.1, 0.995 at β = 0.5). Matches your prediction. The no-disorder curve keeps slope 2.0 up to β = 0.3 (1.92). | |
| 2 | Disordered versus clean: is the echo more or less sensitive to B with disorder? | More sensitive with disorder, by a prefactor of roughly 2–10× in 1 − F (so about 1.5–3× smaller β for the same loss). Reason: the miss from B is a small perturbation of the path. In a random potential, nearby paths separate faster (focusing, branching), so the same perturbation grows. The slope should still be 2 at small β, with a larger coefficient. | **More sensitive, but by far more than 2–10×:** disordered 1 − F over clean 1 − F is 2513, 2510, 2487 and 2238 at β = 0.0003, 0.001, 0.003, 0.01, then 1006 (0.03), 112 (0.1), 29 (0.2), 13 (0.3), 5 (0.5) as the disordered curve saturates. Both curves have slope 2 at small β, as you predicted; only the coefficient differs. The equal-loss β ratio is about 50, not 1.5–3. | |
| 3 | β at which 1 − F_kept first exceeds 1e-3 | β₁ₑ₋₃ ≈ √(1e-3 / c), where c is the coefficient in 1 − F ≈ c·β². For the clean case, 1e-3 corresponds to Δ/σ ≈ 0.06, so B ≈ 0.06·σ·k₀/T². Disorder lowers it, as in row 2. See below for how to get a number. | **Disordered: β ≈ 6.8e-4. Clean: β ≈ 3.4e-2** (interpolations of the group means assuming slope 2, not measured crossings; the grid brackets the disordered value between 0.0003 [1.9e-4] and 0.001 [2.1e-3]). | |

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
| 3 | scripts/field_sweep.py | Guard tolerance on region weight (1e-12, 1e-9, 1e-8) | Stopped the sweep three times: backscatter wrapped through x = 0 (up to 1e-8 at β = 0.2) and, on the kept leg, front reflected off the strip (6.7e-6 at β = 0.003) | Guard now tests the front's position (`FrontGuard`); the kept leg only records its edge weight. Test added |
| 4 | runs/field_sweep.log | `conda run` buffered the output | Each stop had no visible error; the cause was found only by re-running the diagnostic | Read progress from the CSV; run as a tracked task |

## Method improvements

- `--dt-check` (β = 0.5 at dt/2, 3 seeds) was run: pass (see Results).
- The legend in `figures/run-4/field_sweep.png` overlaps the flipped curve; not fixed.
- Test the claim that the kept leg's reflected edge weight changes F only at second order (e.g. rerun β = 0.5 with a wider box). Untested.
- Unvalidated bounds in the tests: kept 1 − F > 1e-4 and ⟨σx⟩² < 0.999 at β = 0.5 on the quick grid.

## Suggested order of work

1. Decide whether the reflected edge weight at β ≥ 0.2 needs a test before those points are quoted.
2. Sign off Phase 4 (tag `v4`), then Phase 5 once A4 (K′ Hamiltonian, Θ, `full_reversal`) is filled in.

(Run time was not recorded cleanly: the sweep was restarted after each guard trip. The log's own estimate late in the sweep was about 0.4 h for 46 runs; my earlier 1–1.5 h estimate for 104 runs was not measured.)

## Changes made

| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Plan: `configs/field_sweep.toml` | A second copy of the geometry could drift from echo.toml | `[field]` and `[field_sweep]` sections in `configs/echo.toml` | One geometry for cases 1–4 |
| Plan: `run_echo` only | Kept and flipped would each redo the forward leg | `run_echo_multi` shares it | Half the forward cost |
| β grid 0.003 to 0.5 | 1 − F_kept was already 1.9e-2 at 0.003, so the 1e-3 crossing was off the grid | Added β = 0.0003 and 0.001 (26 more runs) | The crossing is now bracketed (disordered) |
| Weight guard on the right-edge region | Weight that wraps or reflects in is not the front | `FrontGuard`: leading edge (99% of the weight) against the region start minus 8 front widths | Tests the thing the guard protects; no tolerance to tune |
