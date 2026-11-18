# Time reversal of branched electron flow in graphene (Chem 242)

A split-operator solver for the low-energy Dirac equation in graphene,

    i ∂t ψ = [σ·(p − A(r)) + V(r)] ψ,    ħ = v_F = 1, k0 = 1 (λ = 2π),

used to (1) reproduce branched flow in a smooth random potential and (2) run a Loschmidt echo:
propagate forward, apply time reversal Θ, propagate again, and measure F = |⟨Θψ0|ψ_final⟩|².

Project rules, cases and physics conventions live in [CLAUDE.md](CLAUDE.md).

## Run the tests

```bash
conda activate compbio
pytest -q            # quick config, < 1 min
pytest -q -m slow    # production-config checks
```

Tests marked ★ in the plan fail with `NotImplementedError` until the stubs below are written.

## Stubs written by hand (not by the code assistant)

| Stub | File | Derivation |
|---|---|---|
| `kinetic_step(kx, ky, dt)` | `src/dirac/propagate.py` | A5 |
| `single_valley_reversal(psi)` | `src/dirac/echo.py` | T_v = iσy K |
| `full_reversal(psi_K, psi_Kp)` | `src/dirac/echo.py` | A4 |

## Layout

```
src/dirac/   solver package (grid, states, propagate, potentials, fields, echo, diagnostics, config)
tests/       pytest tests (one per function in src/)
configs/     TOML parameter files; every run reads one
scripts/     one script per figure or sweep
figures/     run-N/*.png plus the .params.json used to make each one
docs/results run-N.md: text output and figure captions per run
runs/, data/ raw arrays and caches (gitignored)
```

Versions: see `requirements-lock.txt`.
