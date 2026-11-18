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

### Found
- A Dirac packet's |ψ|² centroid is not its envelope centre: it is shifted by the Berry connection
  ⟨𝒜⟩ = ⟨(ky, −kx)/2|k|²⟩, ≈ (0.25, −0.43)/k0 for a 30° packet. Now tested as a known answer.
