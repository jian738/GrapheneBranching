import json
from pathlib import Path

import numpy as np
import pytest

from dirac.config import (_json_default, environment_versions, git_revision, load_config, save_params,
                          wavelength)

ROOT = Path(__file__).resolve().parents[1]


def test_wavelength():
    assert wavelength(1.0) == 2 * np.pi
    with pytest.raises(ValueError):
        wavelength(0.0)


def test_quick_config_lengths_converted_from_wavelengths(quick_cfg):
    lam = 2 * np.pi / quick_cfg["physics"]["k0"]
    assert quick_cfg["grid"]["dx"] == quick_cfg["grid"]["dx_lam"] * lam
    assert quick_cfg["front"]["x0"] == quick_cfg["front"]["x0_lam"] * lam
    assert quick_cfg["grid"]["dx_lam"] == 0.125  # the _lam key is kept for the record


def test_lists_converted_and_duplicate_lengths_rejected(tmp_path):
    ok = tmp_path / "ok.toml"
    ok.write_text("[physics]\nk0 = 2.0\n[sweep]\nwidths_lam = [1.0, 2.0]\n")
    cfg = load_config(ok)
    assert cfg["sweep"]["widths"] == [np.pi, 2 * np.pi]  # λ = 2π/k0 = π
    bad = tmp_path / "bad.toml"
    bad.write_text("[physics]\nk0 = 1.0\n[grid]\ndx_lam = 0.125\ndx = 0.8\n")
    with pytest.raises(ValueError):
        load_config(bad)


def test_k0_is_required(tmp_path):
    p = tmp_path / "nok0.toml"
    p.write_text("[physics]\n[grid]\nnx = 5\n")
    with pytest.raises(KeyError):
        load_config(p)


def test_save_params_writes_json_next_to_figure(tmp_path, quick_cfg):
    fig = tmp_path / "run-0" / "demo.png"
    out = save_params(fig, quick_cfg, extra={"seeds": np.arange(3), "F": np.float64(0.5)})
    assert out == tmp_path / "run-0" / "demo.params.json"
    record = json.loads(out.read_text())
    assert record["figure"] == "demo.png"
    assert record["config"]["grid"]["nx"] == quick_cfg["grid"]["nx"]
    assert record["extra"] == {"seeds": [0, 1, 2], "F": 0.5}
    assert set(record) >= {"git_revision", "versions", "created_utc"}


def test_json_default_rejects_unknown_objects():
    assert _json_default(np.int64(3)) == 3
    assert _json_default(Path("a/b")) == "a/b"
    with pytest.raises(TypeError):
        _json_default(object())


def test_git_revision_is_hash_or_unknown(tmp_path):
    rev = git_revision()
    assert rev == "unknown" or len(rev.removesuffix("-dirty")) >= 7
    assert git_revision(tmp_path) == "unknown"  # not a git repo


def test_environment_matches_lock_file():
    """Fails if the compbio env drifts from requirements-lock.txt (seeded results could change)."""
    pinned = {}
    for line in (ROOT / "requirements-lock.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pinned[name] = version
    versions = environment_versions()
    for name in ("numpy", "scipy", "matplotlib"):
        assert versions[name] == pinned[name], f"{name} {versions[name]} != pinned {pinned[name]}"
