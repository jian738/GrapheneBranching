# Run 1: Phase 1, skeleton and free propagation

Status (corrected 2026-11-26; the original said "waiting on the hand-written `kinetic_step`", which is no longer true): `kinetic_step` is
implemented and its tests pass. Branch `phase-1`. Not signed off: no `v1` tag, and the Measured column below is blank.

## In plain words: can we trust the code that moves an electron wave forward in time?

### The question
Everything in this project rests on one program that advances a graphene electron wave through time. If it leaks probability, moves the wave at the wrong speed, or drifts with the time step, every later result is suspect. Predicted answer: it conserves probability to round-off, moves the wave at speed 1, and its error shrinks 4-fold when the time step is halved.

### The idea
Cross a city by alternating short moves east and north. If you take half a step of one kind, a full step of the other, then half a step of the first again, the zigzag is symmetric and its error is much smaller. The program does this with two kinds of move: one where the landscape acts (easy in real space) and one where the wave travels (easy in momentum space), joined by a fast Fourier transform.

### How we did it
1. Build an odd-sized grid (odd sizes keep every momentum paired with its opposite, which time reversal needs later).
2. Write the landscape step for each grid point.
3. You derived and wrote the travel step by hand (the exact formula for free motion).
4. Chain them into one symmetric step and repeat it many times.
5. Test the pieces separately, then together.

### How we know the code is right
- Your travel step is compared with a general-purpose matrix exponential from SciPy at 50 random points. The test threshold is 1e-12.
- Known answers: a free flat front must move at speed 1; a tilted packet must move at its predicted average velocity; the packet's centre is shifted by a known amount (the Berry shift, about (+0.25, −0.43) for a 30° packet), and the test checks for it.
- A test that could fail: the stepper was first tested with stand-in travel steps, so a bug in the stepper and a bug in your formula could be told apart.
- Rules fixed before data: the thresholds (for example 1e-10 for probability drift) are in the tests, and your three predictions are in the table below.
- Error bars: not applicable here; these are exact-answer tests with fixed thresholds.

### What we found
The 15 tests that failed on 2026-11-18, only because your formula did not exist yet, now pass (checked 2026-11-26). The full suite is at 143 passed, 2 expected failures. Passing means the numbers are inside the thresholds. The actual values of your three predicted quantities (the probability drift after 1000 steps, the 30° packet's speed, the error ratio on halving the time step) were never written into this report, so the Measured column is still blank. The speed and cost numbers from the benchmark script are also not recorded in the repo.

### Why it matters
It is the positive control for the whole pipeline, like checking a docking program reproduces a known crystal pose before screening a library.

## Results

Test suite on 2026-11-18 (`pytest -q`, quick config, 135 × 135 grid, dx = λ/8):

```
15 failed, 42 passed in 0.60s
```

All 15 failures are `NotImplementedError` from the `kinetic_step` stub (`test_kinetic_stub.py` 7,
`test_free_packet.py` 5, `test_convergence.py` 3). Every test that does not need the stub passes.

Not yet run (need the stub): norm conservation, speed, upper-cone, dt-convergence tests, and
`scripts/benchmark.py`. No time or memory numbers exist yet; the plan's figures are still estimates.

### Your predictions (record before the first propagation run)

| # | Question | Prediction | Measured |
|---|---|---|---|
| 1 | Norm error \|‖ψ‖² − 1\| after 1000 free steps | ~1e-14 (plausible range 1e-15 to 1e-13). U is exactly unitary, so the only source is complex128 rounding (ε ≈ 1.1e-16 per operation) in the two FFTs and the 2×2 multiply each step. If the errors are random they grow like √N, giving √1000 · ~3e-16 ≈ 1e-14. If they all push the same way they grow like N, giving up to ~1e-13. Either way it is far below the 1e-10 test threshold. | |
| 2 | Centroid speed of the 30° packet: exactly 1, or less? Why? | Less than 1, by a small amount, directed along 30°. Each plane-wave component moves at speed exactly 1 along its own k̂. The packet has a spread of k, so its components point in slightly different directions. The centroid velocity is the weighted average ⟨k̂⟩, and an average of unit vectors with different directions is shorter than 1. For a narrow packet the deficit is about ⟨δθ²⟩/2, where δθ is the angular spread. It should match ⟨k̂⟩ to ~1e-8 because free propagation is exact. | |
| 3 | Error ratio when dt is halved (bump potential) | ≈ 4.0 (within about 3.9–4.1). Strang splitting has a global error of O(dt²), so halving dt divides the error by 2² = 4. A finite dt adds a small higher-order correction, so the measured value won't be exactly 4. | |
## Walkthrough

- `grid.make_grid` refuses even sizes. On an odd grid every k has an exact −k partner (tested bit for bit),
  which time reversal needs.
- `states` builds the plane front and the 30° packet in k-space, projected onto the upper cone at each k.
  The front's lower-cone weight is < 1e-28 and its density is the same at every y to 1e-14.
- `propagate.StrangStepper` precomputes K(dt) (from `kinetic_step`) and P(dt/2) (batched eigh) and applies
  the full palindrome every step.
- The stepper is checked without the kinetic step: an identity placeholder gives P(dt/2)P(dt/2) = P(dt)
  to 1e-13; a scalar e^{−i dt kx} placeholder moves the packet by exactly +dt in x and 0 in y (1e-10).
- `apply_hamiltonian`: exact on grid plane waves (|k| and |k − A|, 1e-12) and Hermitian (1e-12 relative).
  The velocity identity 2 Im⟨xψ|Hψ⟩ = ⟨k̂⟩ holds to 1e-10 for the 30° packet at t = 0, so the 1e-8
  centroid-velocity test is achievable on this grid.

## What works well

- Placeholder kinetic matrices isolate my stepper code from your stub. If `test_kinetic_stub.py` passes and
  `test_free_packet.py` fails, the bug is in the stepper.
- Fields are read-only inside the stepper, inputs are never modified, and complex V/A or W < 0 are rejected.

## Bugs

| # | File | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | tests/test_states.py | Expected the 30° packet's centroid at its envelope centre (x0, y0) | Failed by exactly 0.25 in x | Test now expects x0 + ⟨𝒜⟩ (Berry connection), see below |
| 2 | tests/test_states.py | Norm tolerance 1e-14 | Failed at 2.7e-14 (summation round-off ≈ √N·ε) | Tolerance 1e-12 |

## Method notes

- **Berry-connection shift.** For ψ̂(k) = c(k) u(k) e^{−ik·r0} with u = (1, e^{iθ_k})/√2, the centroid is
  ⟨r⟩ = r0 + ⟨𝒜⟩, 𝒜 = i⟨u|∇_k u⟩ = (ky, −kx)/(2|k|²). At 30° that is ≈ (+0.25, −0.43)/k0, as measured.
  The shift depends on the spinor gauge; it vanishes for the front (θ_k = 0 everywhere). Relevant to A3.
- **Unvalidated threshold.** The dt-convergence window [3.5, 4.5] assumes dt = 0.2 is in the asymptotic
  regime. If your stub passes its unit tests but this test fails, the likely cause is a dt⁴ correction,
  not your code; I will explain before changing anything.

## Suggested order of work

1. Write `kinetic_step` (A5) and run `pytest -q tests/test_kinetic_stub.py` until it passes.
2. Record predictions 1–3 above, then run `pytest -q` (all 57 tests).
3. Run `python scripts/benchmark.py` and paste the table here; it replaces the plan's time estimates.
4. Accept Phase 1 → tag `v1`, merge to `main`, start Phase 2.

## Changes made

| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Empty repo | Nothing to test | `src/dirac/` package, 57 tests, quick config | Phase 1 skeleton per the plan |
| Packet test assumed centroid = envelope centre | False for Dirac spinors | Tests the Berry-shifted centroid | Later centroid/velocity tests rely on the right reference point |
| 1e-14 norm tolerances | Below round-off | 1e-12 | Still 100× tighter than the 1e-10 conservation test |
