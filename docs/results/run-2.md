# Run 2: Phase 2, branched flow (sweep run 2026-11-25)

Status: **pilot and onset sweep run** (50 runs: 5 ε × 10 seeds, seeds 1000–1009). Branch `phase-2`, stacked on `phase-1`. The
lines below the sweep section were written on 2026-11-23, when nothing had run; the two lines that became false are corrected here.

## In plain words: does the electron wave split into branches, and how fast does that happen as the landscape gets rougher?

### The question
When an electron crosses a smooth, bumpy landscape, it does not spread evenly. It piles into narrow bright streams that split further downstream, like rivers in a delta. We want to know how far the wave travels before the first branching, d_c, and how d_c shrinks as the bumps get stronger. Theory (Kaplan; Mattheakis et al.) predicts d_c grows as the bump strength ε to the power −2/3.

### The idea
Light through a rippled glass of water makes bright lines on the table. Rays bunch where the glass focuses them. Here the "glass" is a random potential and the rays are electron paths.

### How we did it
1. Make a random landscape from a seed, smoothed over 5 wavelengths.
2. Send in a flat front of electron wave and add up how much probability passes each point (the fluence).
3. Measure how uneven the fluence is across the width at each distance (the scintillation index, SI).
4. Read off d_c from the SI curve.
5. Repeat for 5 bump strengths ε (0.05 to 0.1) and 10 seeds each, 50 runs.
6. Fit log d_c against log ε; get a 95% interval by resampling seeds.

### How we know the code is right
- The landscape generator reproduces its target correlation within 0.03 over 40 seeds, with exact zero mean and exact spread.
- The SI and entropy measures were tested on known cases (uniform: SI = 0; random speckle: SI about 1).
- Two ways of reading d_c (the rising edge and the first peak) were tested on made-up curves with the −2/3 slope built in. The edge reading gave −0.724 when its smoothing was too wide, and −1.012 when peak widths did not scale. So we chose the estimator and the smoothing before the sweep and kept the other as a cross-check.
- Same seeds at every ε, so differences come from ε, not from luck.
- Error bars: bootstrap over seeds. We have not checked them against an independent estimate.

### What we found
The map of one run shows bright streams that split downstream. Whether they count as branches is your call. d_c falls from 23.9 λ (ε = 0.05) to 15.7 λ (ε = 0.1) by the edge estimator, and from 35.4 λ to 20.1 λ by the first-peak estimator. The fitted slopes are −0.613 [−0.756, −0.489] and −0.832 [−1.041, −0.494]. Both intervals contain −2/3. But the curves do not collapse onto one shape when plotted against distance over d_c (residual 0.121, above the 0.06 we set for trouble), so the edge estimate is outside the regime where we validated it, and the two slopes differ by 0.22. This is neither a confirmation nor a refutation. Two of your predictions missed: the first peak was at 36.4 λ in the pilot (you said about 74 λ) and 20.1 λ at ε = 0.1 (you said 23 to 70 λ).

### Why it matters
It shows we have a branched flow worth trying to reverse. It is like checking that a screening library's hit rate matches its expected base rate before trusting enrichment numbers.

## Results

### Onset sweep (2026-11-25): fitted exponent −0.61 (edge) and −0.83 (peak); both CIs contain −2/3, the fit is not trustworthy

Sweep: `python scripts/onset_sweep.py`, then `python scripts/plot_onset.py`. Estimator chosen on 2026-11-24, before the sweep.
Figures: `figures/run-2/onset.png` (SI curves and fit), `onset_collapse.png` (SI against (x − onset)/d_c). Values: `onset_dc.csv`,
`onset.params.json`. d_c is measured from the disorder onset, in λ.

| ε | d_c, edge (primary) | d_c, first SI peak (secondary) |
|---|---|---|
| 0.05 | 23.9 | 35.4 |
| 0.059 | 21.6 | 32.5 |
| 0.071 | 19.1 | 28.6 |
| 0.084 | 17.3 | 23.6 |
| 0.1 | 15.7 | 20.1 |

| Estimator | Slope | 95% CI | Contains −2/3 |
|---|---|---|---|
| edge (primary) | −0.613 | [−0.756, −0.489] | yes |
| first peak (secondary) | −0.832 | [−1.041, −0.494] | yes |

- Collapse residual 0.121. On synthetic data, below 0.03 means self-similar curves and above 0.06 means fixed-width peaks. So the
  edge estimator is outside the regime where it was validated.
- The two slopes differ by 0.22, about the width of either CI. Neither synthetic case predicts this pattern: for fixed-width
  peaks the edge slope should be near −1.0 and the peak slope near −0.67; the real data give −0.61 and −0.83.
- Reading: the data do not exclude −2/3 and do not confirm it. They also do not exclude −1/2 (edge CI upper end −0.49).
  The ε range is a factor of 2, so the lever arm is weak. The peak CI half-width is about 0.28, above the plan's ±0.2 trigger for
  asking before extending ε. Not extended: your decision.
- The d_c ratio between ε = 0.05 and 0.1 is 1.52 (edge) and 1.76 (peak). The ε^(−2/3) ratio is 1.59.
- The ε = 0.05 first peak is 35.4 λ over 10 seeds; the pilot (seed 1000 alone) gave 36.4 λ.
- Not checked: ray tracing as an independent estimate of the first caustic; edge_frac 0.3 and 0.7; whether SI settles near 1
  (prediction 4 rests on the single-seed pilot).

Test suite on 2026-11-23, before `kinetic_step` existed (`pytest -q`): **73 passed, 18 failed, 1 xfailed.** All 18 failures are
`NotImplementedError` from the `kinetic_step` stub (15 from Phase 1, plus the absorber test and two run-assembly
tests). The xfail is a known estimator limitation (below).

(Superseded by the sweep section above.) The synthetic-data tables below validate the measures.

**Known-answer validation of the onset estimator** (synthetic SI curves with d_c ∝ ε^(−2/3) built in, 10 seeds
shared across ε, the production geometry):

| SI peak width | Rising background | Fitted slope | 95% CI | Contains −2/3 |
|---|---|---|---|---|
| 3 λ | off | −0.684 | [−0.730, −0.609] | yes |
| 3 λ | on | −0.680 | [−0.727, −0.614] | yes |
| 10 λ | off | −0.671 | [−0.677, −0.659] | yes |
| 10 λ | on | −0.653 | [−0.658, −0.640] | **no** |

So the first-peak estimator is unbiased for narrow SI peaks, but a broad peak (comparable to d_c/3) on a rising
background flattens the slope by ≈ 0.014, and the shared seeds make the CI narrow enough to exclude −2/3.
Which regime the real data are in is unknown until the pilot run.

### Your predictions (record before the pilot run)

| # | Question | Prediction | Measured |
|---|---|---|---|
| 1 | Does the SI peak at ε = 0.05 fall inside the 123 λ analysis window? | Yes, at about 74 λ (range 37–110 λ for C = 1–3). It is inside but with limited margin: if the real prefactor is above about 3, the peak moves out of the window. Reason: the first-caustic distance scales as ξ · ε^(−2/3), with ξ = 5 λ and ε^(−2/3) = 7.4. |  Pilot (ε = 0.05, seed 1000): yes. First SI peak d_c = 36.4 λ after onset, about half the predicted 74 λ. Max SI in window 1.84. |
| 2 | Where does SI peak at ε = 0.1, in λ after the disorder onset? | About 46 λ (range 23–70 λ). Same scaling, with ε^(−2/3) = 4.6. The ε = 0.05 peak should be 2^(2/3) ≈ 1.59× farther out. | First SI peak 20.1 λ (edge: 15.7 λ). Below your range of 23–70 λ. The 1.59× ratio between ε = 0.05 and 0.1 came out 1.76 (peak) and 1.52 (edge). |
| 3 | Fitted onset exponent (and is −2/3 inside its CI)? | Exponent ≈ −0.67, with −2/3 inside the CI. Expect a wide CI (roughly ±0.2–0.3): the sweep covers only a factor of 2 in ε, so −2/3 and the single-lens alternative −1/2 differ by only ~12% in peak position (1.59 vs 1.41 between the ends). | Edge −0.613 [−0.756, −0.489]; peak −0.832 [−1.041, −0.494]. −2/3 is inside both. Your CI width guess (±0.2–0.3) fits the peak estimator (±0.28) and is wider than the edge one (±0.13). Collapse residual 0.121: treat as unreliable. |
| 4 | After the peak, does SI settle near 1 (speckle) or stay above it? | Stays above 1 within the window. At ε = 0.1 the window is only about 2.7 branching lengths, which is too short for branches to overlap into speckle. |  Pilot: no. SI falls to about 1 by 85 λ after onset, then oscillates 0.7–1.4 and ends near 0.65, below 1 (one seed, ε = 0.05 only). |
### Figures (copies in `run-2-figures/`; originals and their `.params.json` stay in `figures/run-2/`)

![Pilot map](run-2-figures/branched_flow_eps0.0500_seed1000.png)

*Figure 1. Pilot run, ε = 0.05, ξ = 5 λ, seed 1000. Top to bottom: the random potential (the grey strip at left is the disorder-free launch region); the probability density at t = 140; the fluence, where bright streams fan out and split; the scintillation index across y, with the first peak at d_c = 36.4 λ after the disorder onset (blue dot); the transverse entropy, which falls from ln n_y = 6.0 to about 5.4. One seed only.*

![SI curves and fit](run-2-figures/onset.png)

*Figure 2. Left: SI averaged over 10 seeds for the five ε, with the edge-estimator d_c marked. Right: d_c against ε on log axes with the least-squares fit (slope −0.61, 95% CI [−0.76, −0.49]) and a reference line of slope −2/3.*

![Collapse test](run-2-figures/onset_collapse.png)

*Figure 3. The same SI curves against distance divided by d_c. If the curves had one shape they would lie on top of each other (residual 0). Residual 0.121: the rising edge lines up, but the peak heights differ (about 1.6 to 1.9 by eye) and the tails separate. The rise at 5 to 6 d_c is near the end of the analysis window; we have not investigated it.*

## Walkthrough

- `potentials.gaussian_random_potential`: white noise filtered by exp(−k²ξ²/4), so ⟨V(r)V(0)⟩ = V_rms² exp(−r²/2ξ²).
  Measured over 40 seeds, C(r)/C(0) matches within 0.03 at 0.5, 1 and 1.6 ξ. Exact zero mean and rms per
  realization; one seed gives the same landscape at every ε.
- `smooth_window_x` keeps disorder out of the launch region and the absorbers; `absorbing_layer` is a quadratic
  ramp over 5 λ (strength 0.3).
- `diagnostics`: SI and entropy validated on known cases (uniform: 0 and ln N; speckle: 1 ± 0.05 and
  ln N − (1 − γ)); the first-caustic finder returns NaN if SI is still rising at the window edge.
- `build.py` assembles a run from `configs/branching.toml`; a test checks that config without running it.
- `plotting.py` (dataviz method, light mode): diverging blue↔red for V, one-hue blue for |ψ|² and fluence
  (√ scale), ordinal blue ramp for ε. Layout checked on synthetic renders: maps at true aspect (3.26 vs 3.27).
- Scripts: `branched_flow_maps.py` (one run, pilot), `onset_sweep.py` (resumable, refuses to mix configs),
  `plot_onset.py` (fit, figure, CSV, params).

## What works well

- Common random numbers: the 10 landscapes are identical at every ε, so the slope CI is narrow (±0.01 on the
  synthetic sweep), like scoring every model against the same decoy set.
- The sweep writes one small file per run and can resume after an interruption.

## Bugs

| # | File | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | tests/test_states.py | Expected zero left-moving weight for the front | Failed at 5e-23: the Gaussian really has a kx < 0 tail | Threshold 1e-20 |
| 2 | src/dirac/plotting.py | 256-entry diverging map has no entry at 0.5 | V = 0 drawn faintly red | N = 257 |
| 3 | tests/test_plotting.py | Read the centred title slot | Found no titles (style left-aligns them) | `get_title(loc="left")` |
| 4 | src/dirac/diagnostics.py | Onset estimator biased for broad SI peaks on a rising background | Slope −0.653, CI excludes −2/3 on synthetic data | Not fixed in the first-peak estimator: recorded as strict xfail. On 2026-11-24 an edge estimator and a collapse check were added (see Estimator choice) |

## Method improvements (for you to decide after the pilot)

If the pilot's SI peak is broad (width ≳ d_c/3) with a sloping background, choose an estimator before the sweep:
1. Fit d_c = a ε^(−ν) + b (absorbs a constant offset; costs a parameter with only 5 ε values).
2. Locate the peak of SI minus a smooth background fit.
3. Measure Mattheakis's own observable, the mean first ray caustic, by ray tracing on the same landscapes.
Each must pass the synthetic known-answer table above before it is used.

## Estimator choice (2026-11-24, before any sweep)

Primary estimator: **rising edge**, d_c = distance where the seed-averaged SI first reaches 0.5 × its first-peak height,
smoothing 0.5 λ (was 2.5 λ). Secondary, always reported: first-peak position. Diagnostic: collapse residual of SI against
(x − onset)/d_c. All from synthetic known-answer sweeps (production geometry, 10 seeds, 5 ε, true exponent −2/3);
`tests/test_edge_estimator.py`.

| Curves | Estimator (smoothing) | Slope [95% CI] | Contains −2/3 | Collapse residual |
|---|---|---|---|---|
| scaling (width ∝ d_c), bg | edge (0.5 λ) | −0.668 [−0.671, −0.665] | yes | 0.008 |
| scaling, bg | edge (2.5 λ) | −0.724 [−0.728, −0.721] | **no** | n/a |
| scaling, bg | peak (2.5 λ) | −0.661 [−0.669, −0.658] | yes | n/a |
| fixed 10 λ width, bg | edge (0.5 λ) | −1.012 | **no** | 0.169 |
| fixed 10 λ width, bg | peak (0.5 λ) | −0.666 | yes | 0.075 |

- Edge is unbiased when SI keeps one shape and stretches with d_c, but only with smoothing below the peak width.
- Edge fails badly (−1.0) when the peak width does not scale with d_c. Peak is fine there. The two fail in
  complementary regimes, so the collapse residual decides: scaling < 0.03, fixed-width > 0.06 on synthetic data.
- If the real collapse residual is large, no single estimator is trustworthy: report that, with both slopes.
- Pilot (ε = 0.05, seed 1000, real SI): edge 27.6–28.1 λ and peak 35.0–36.4 λ for smoothing 0.25–2.5 λ. Stable in smoothing.
- Caveat: the synthetic curves are mine, not physics. They show what each estimator does under two assumptions, not which holds.

## Suggested order of work

1. Write `kinetic_step`; run `pytest -q` (Phase 1 sign-off; record run-1 predictions first).
2. Record the predictions above. Run the pilot: `python scripts/branched_flow_maps.py` (≈ 3–6 min, unmeasured).
3. Look at the figure: are there branches (your call), is d_c inside the window, how wide is the SI peak?
4. Choose the estimator (above), then run `python scripts/onset_sweep.py` overnight (50 runs, ≈ 2.5–5 h,
   unmeasured) and `python scripts/plot_onset.py`.

## Changes made

| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Plan: two configs (branching, onset) | Two copies of the geometry could drift | One `configs/branching.toml` | Maps and sweep share one geometry |
| Plan: `fit_power_law(eps, d_by_seed)` | d_c is defined on the seed-averaged SI, so d values per seed do not exist | `onset_exponent` resamples SI curves, jointly across ε | The bootstrap matches the estimator |
| Plan grid 1215 × 405 | Front σx = 3 λ needs 26 λ of launch region | 1323 × 405 (165 λ) | Disorder region ≈ 2 × the rough d_c estimate at ε = 0.05 |
| Plan: 4 modules for Phase 2 | Scripts would duplicate assembly and plotting code | `build.py`, `plotting.py` added | One source of truth (CLAUDE.md) |
