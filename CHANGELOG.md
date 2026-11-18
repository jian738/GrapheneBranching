# Changelog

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
