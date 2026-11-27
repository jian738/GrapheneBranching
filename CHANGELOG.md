# Changelog

## Unreleased (branch `phase-3`, stacked on `phase-2`)

### Added
- `echo`: `fidelity`, `AbsorberGuard`, `run_echo`/`run_echo_multi` (shared forward leg), and your `single_valley_reversal`.
- `fields`: magnetic strip vector potential (Landau gauge, exact tanh-edge integral, periodic reset), curl check, β and tesla conversions.
- `build.build_echo_setup`, `build.build_field_echo`; `configs/echo.toml`; scripts `echo_disorder_only.py`, `field_sweep.py`, `plot_field_sweep.py`;
  `plotting.plot_field_sweep`; `docs/results/run-3.md`, `run-4.md`.

### Found
- Case 2 sweep (130 runs): flipped echo exact to 2e-12 at every β; kept 1 − F ∝ β² at small β (slope 2.0), saturating near 1 by β = 0.1; about 2500× larger with disorder than without at small β. dt check passed. See docs/results/run-4.md.
- Guard replaced by `FrontGuard` (front position, not region weight): wrapped and strip-reflected weight tripped every tolerance tried (1e-12, 1e-9, 1e-8). Kept leg records its edge weight, never raises. β = 0.0003 and 0.001 added to the sweep.
- Case 1 echo: 1 − F = 3.0e-13, 3.6e-13, 2.8e-13 (3 seeds). Guard is now direction-aware with `guard_tol` = 1e-9 (decision 2026-11-25); the direction filter has a ~1e-11 artifact floor.
- Forward leg alone puts up to 6e-11 into the left absorbing layer (upper-cone backscatter) and loses 6e-11 to 2.3e-10 of the norm, so
  an absorber-on echo cannot reach 1e-10. With the absorber off, 1 − F ≈ 3e-13. Decision (yours, 2026-11-25): echo runs use no absorber; `strength = 0` in `configs/echo.toml`, guard on the right edge only.
- Your ⟨σx⟩² result for the clean kept echo holds numerically (1e-10) once the front is wide enough to be a σx eigenstate.

## Unreleased (branch `phase-2`, stacked on `phase-1`)

### Added
- `potentials`: Gaussian-correlated random potential (exact mean/rms per seed, same landscape at every ε),
  raised-cosine disorder window, quadratic absorbing layer.
- `diagnostics`: fluence and snapshot observers; scintillation index and branched-flow entropy validated on known
  cases; first-caustic finder (NaN when the domain is too short); onset exponent with a seed bootstrap shared
  across ε; generic bootstrap CI.
- `build`: run assembly from one config (`configs/branching.toml`), `run_branching`, resumable sweep files.
- `plotting`: project figure style (dataviz method), branching and onset figures, checked on synthetic renders.
- `states.directional_weights` (right- vs left-moving weight by cone projection).
- Scripts `branched_flow_maps.py`, `onset_sweep.py`, `plot_onset.py`; `docs/results/run-2.md`.

- `diagnostics.rising_edge_distance`, `onset_exponent(method="edge")`, `collapse_residual`; `plotting.plot_collapse`;
  `plot_onset.py` reports primary and secondary estimators and a collapse figure. Config: `estimator = "edge"`,
  `edge_frac = 0.5`, `smooth_lam` 2.5 → 0.5 (validated on synthetic sweeps, see run-2.md).

### Found
- Onset sweep (5 ε × 10 seeds): edge slope −0.613 [−0.756, −0.489], peak slope −0.832 [−1.041, −0.494]; both CIs contain −2/3. Collapse residual 0.121 (> 0.06), so the edge estimator is outside its validated regime and the fit is not trustworthy. See docs/results/run-2.md.
- On synthetic data with exponent −2/3 built in, the first-peak onset estimator returns −0.653 (CI excludes
  −2/3) when the SI peak is broad (10 λ) on a rising background; unbiased for narrow peaks or flat background.
  Recorded as a strict xfail; estimator choice deferred to after the pilot run.

## Unreleased (branch `phase-1`)

### Added
- Project scaffold: `pyproject.toml` (pytest imports `src/` directly, so there is no install step; RuntimeWarnings are errors),
  `.gitignore` (raw `runs/` and `data/` never committed), `requirements-lock.txt` (exact versions of the compbio env),
  `README.md`, and the project `CLAUDE.md`.
- `config.py` (TOML configs with lengths in wavelengths; `save_params` writes `<figure>.params.json`),
  `grid.py` (odd-size periodic grid, FFT conventions, inner products), `states.py` (upper-cone plane front and
  2D packet built in k-space, band projection, centroid, ⟨k̂⟩ velocity), `potentials.gaussian_bump`,
  `configs/quick.toml`, and 28 tests.
- `propagate.py`: `StrangStepper` (P(dt/2) K(dt) P(dt/2), no fused half-steps, read-only fields), `propagate`
  with observers (never renormalizes), `position_matrices` (batched eigh, rejects complex fields and W < 0),
  `apply_hamiltonian` (spectral Hψ for symmetry tests), and the **`kinetic_step` stub** (hand-written, task A5).
- 14 stepper tests that need no kinetic step (placeholders check step order and FFT axes), and 15 ★ tests
  (`test_kinetic_stub.py`, `test_free_packet.py`, `test_convergence.py`) that fail with `NotImplementedError`
  until the stub is written.
- `scripts/benchmark.py` (setup time, ms/step, peak memory on the three planned grids; needs the stub) and
  `docs/results/run-1.md` (test results so far, prediction table, bugs found).

### Found
- A Dirac packet's |ψ|² centroid is not its envelope centre: it is shifted by the Berry connection
  ⟨𝒜⟩ = ⟨(ky, −kx)/2|k|²⟩, ≈ (0.25, −0.43)/k0 for a 30° packet. Now tested as a known answer.
