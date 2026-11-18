# Chem 242 Final Project: Time Reversal of Branched Electron Flow in Graphene

## What this project is
A numerical Loschmidt echo for 2D Dirac electrons (graphene, low-energy model) crossing a
smooth, weak random potential. Forward propagation produces branched flow; a time-reversal
operator is applied; propagation repeats; fidelity F = |<psi0|psi_echo>|^2 is measured.

Cases to compare:
1. Random potential only (expect F = 1 to round-off)
2. + real magnetic field B, reversed with B kept (expect F < 1) and with B flipped (expect F = 1)
3. + strain pseudo-field A_s: single-valley reversal (expect F < 1) vs full reversal with valley swap (expect F = 1)
4. Fragility: small perturbation dV on the backward leg (measure how F decays)

Due date: December 18, 2026. Core = cases 1 and 2. Stretch = cases 3 and 4, conical-intersection companion.

## I am learning this material. Rules for Claude
- Do NOT implement these yourself. Leave a stub with a docstring and a failing test, and tell me:
  - the exact kinetic step exp(-i dt sigma.k) (derivation task A5)
  - the time-reversal operators: single-valley T_v = i sigma_y K, and the full two-valley Theta (task A4)
- Explain any numerical choice you make (grid size, dt, boundary layer) in one or two sentences.
- Every function in src/ gets a pytest test in tests/.
- Never change physical parameters silently; they live in config files or function arguments.
- Fix random seeds for every disorder realization so runs are reproducible.
- When a test fails, explain the likely physics or numerics reason before changing code.

## Physics conventions (fill in from my derivations; do not guess)
- Units: hbar = v_F = 1. Length unit set by carrier wavevector k0 = 1 (wavelength ~ 6.3).
- Valley K Hamiltonian: H_K = sigma_x p_x + sigma_y p_y + V(r) - sigma . A(r)
- Valley K' Hamiltonian: TODO (from A4; conventions differ between sources)
- Full time reversal Theta mapping K -> K': TODO (from A4)
- Strain field: A_s enters with opposite sign in K and K'. Real field: same sign in both.

## Numerics
- Symmetric (Strang) split-operator: half potential step, full kinetic step, half potential step.
- Position step: V(r) * identity - sigma . A(r), a 2x2 matrix exponential per grid point.
- Kinetic step: 2x2 per k-point after fft2 (stub; I write it).
- Grid: at least 8 points per wavelength. Periodic in y. Absorbing layers in x.
- Reverse before the packet reaches the absorbing layers; absorption breaks reversibility.
- Initial packet: Gaussian, projected onto the upper (positive-energy) cone.
- Random potential: white noise filtered by a Gaussian of correlation length xi (~5 wavelengths),
  scaled to V_rms / E in [0.05, 0.1].
- Real B: confined to a strip, constant A outside, so the periodic y-grid still works.

## Validation checks (must pass before any physics run)
- Free packet moves at speed 1; norm conserved to 1e-10.
- Halving dt changes observables negligibly.
- Disorder-only echo returns F = 1 to round-off (symmetric splitting is exactly reversible).
- Branching onset scales with disorder consistently with Mattheakis, Tsironis & Kaxiras, EPL 2018.

## Layout
- src/dirac/grid.py         grid and k-space setup
- src/dirac/propagate.py    split-operator stepping
- src/dirac/potentials.py   correlated random potential
- src/dirac/fields.py       real B strip, strain pseudo-field
- src/dirac/echo.py         echo protocol and fidelity
- src/dirac/diagnostics.py  scintillation index, branched flow entropy
- tests/                    pytest tests
- scripts/                  one script per figure or sweep
- figures/                  saved plots (png plus the parameters used)

## Tools
Python 3, numpy, scipy, matplotlib, pytest.
