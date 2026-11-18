"""Read TOML run configs and record the parameters used for each figure.

Lengths in config files are given in wavelengths λ = 2π/k0 with the suffix `_lam`, because that is how the
proposal states them (ξ ≈ 5 λ, 8 points per λ). `load_config` adds the same length in code units (1/k0).
"""
from __future__ import annotations

import json
import platform
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LAM_SUFFIX = "_lam"
REPO_ROOT = Path(__file__).resolve().parents[2]


def wavelength(k0: float) -> float:
    """Return the carrier wavelength λ = 2π/k0 (code units). Raises ValueError if k0 ≤ 0."""
    if not k0 > 0:
        raise ValueError(f"k0 must be positive, got {k0}")
    return 2.0 * np.pi / k0


def _add_code_lengths(table: dict, lam: float) -> None:
    """In place: for every key `name_lam` in `table` (recursively), add `name` = value·λ (number or list).

    Raises ValueError if `name` already exists, because a length given twice could disagree.
    """
    for key in list(table):
        value = table[key]
        if isinstance(value, dict):
            _add_code_lengths(value, lam)
        elif key.endswith(LAM_SUFFIX):
            base = key[: -len(LAM_SUFFIX)]
            if base in table:
                raise ValueError(f"config defines both '{key}' and '{base}'; give each length once, in wavelengths")
            if isinstance(value, list):
                table[base] = [float(v) * lam for v in value]
            else:
                table[base] = float(value) * lam


def load_config(path) -> dict:
    """Load a TOML config and add code-unit lengths.

    In:  path to a .toml file whose [physics] table contains k0.
    Out: nested dict. For each key `name_lam` (length in wavelengths) a sibling `name` = value·2π/k0 is added;
         the `_lam` key is kept so saved params show what was asked for. `_source` records the file path.
    Raises KeyError if [physics].k0 is missing; ValueError if a length is given both ways.
    """
    path = Path(path)
    with path.open("rb") as fh:
        cfg = tomllib.load(fh)
    lam = wavelength(cfg["physics"]["k0"])
    _add_code_lengths(cfg, lam)
    cfg["_source"] = str(path)
    return cfg


def git_revision(repo_dir=None) -> str:
    """Return the short commit hash of `repo_dir` (default: this repo), plus '-dirty' if tracked files have
    uncommitted changes; 'unknown' if git is unavailable. Untracked files (e.g. a new figure) do not count."""
    repo_dir = Path(repo_dir) if repo_dir is not None else REPO_ROOT
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo_dir,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return rev + ("-dirty" if dirty else "")


def environment_versions() -> dict:
    """Return the versions of python, numpy, scipy and matplotlib (the packages pinned in requirements-lock.txt)."""
    import matplotlib
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _json_default(obj):
    """json.dump hook: numpy arrays → lists, numpy scalars → Python scalars, Paths → str; else TypeError."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot serialize {type(obj).__name__} to JSON")


def save_params(fig_path, cfg: dict, extra: dict | None = None) -> Path:
    """Write `<figure stem>.params.json` next to a figure, so every figure carries the parameters that made it.

    In:  fig_path (the figure's path; it need not exist yet), cfg (from load_config), extra (e.g. seeds, fit results).
    Out: path of the JSON file. It holds the config, extra, git revision, package versions and a UTC timestamp.
    """
    fig_path = Path(fig_path)
    out = fig_path.with_name(fig_path.stem + ".params.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "figure": fig_path.name,
        "config": cfg,
        "extra": extra or {},
        "git_revision": git_revision(),
        "versions": environment_versions(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with out.open("w") as fh:
        json.dump(record, fh, indent=2, default=_json_default)
    return out
