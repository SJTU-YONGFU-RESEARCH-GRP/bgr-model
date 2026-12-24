"""Native ngspice two-path physical noise engine parity and regression tests."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bgr_model import (
    banba_0v6_preset,
    brokaw_1v22_preset,
    kuijk_1v25_preset,
    malcovati_1v0_preset,
    simulate_noise,
    with_physical_noise,
)
from bgr_model.compare import within_relative_tol
from bgr_model.io import read_ngspice_wrdata_real
from bgr_model.ngspice_engine import (
    find_ngspice_executable,
    render_noise_netlist,
    simulate_noise_ngspice,
)

pytestmark = pytest.mark.skipif(
    shutil.which("ngspice") is None,
    reason="ngspice not installed on PATH",
)

_SCALAR_KEYS = (
    "en_1hz_v_per_sqrt_hz",
    "en_white_v_per_sqrt_hz",
    "flicker_corner_hz",
    "integrated_noise_v",
)


def _assert_noise_parity(
    py_res: dict,
    ng_res: dict,
    *,
    rtol: float,
) -> None:
    """Assert scalar metrics and full-spectrum point-by-point parity within ``rtol``."""
    assert ng_res["source"] == "ngspice"
    for key in _SCALAR_KEYS:
        assert within_relative_tol(py_res[key], ng_res[key], rtol=rtol), (
            f"{key} mismatch: python={py_res[key]:.6e}, ngspice={ng_res[key]:.6e}"
        )

    py_f = np.asarray(py_res["frequency_hz"], dtype=np.float64)
    ng_f = np.asarray(ng_res["frequency_hz"], dtype=np.float64)
    py_en = np.asarray(py_res["en_v_per_sqrt_hz"], dtype=np.float64)
    ng_en = np.asarray(ng_res["en_v_per_sqrt_hz"], dtype=np.float64)
    assert len(py_f) == len(ng_f)
    assert np.allclose(py_f, ng_f, rtol=1.0e-6)

    max_rel_err = float(np.max(np.abs(ng_en - py_en) / np.maximum(py_en, 1.0e-30)))
    assert max_rel_err <= rtol, f"max spectrum rel err {max_rel_err:.6e} > {rtol:.6e}"


def test_behavioral_zero_regression(tmp_path: Path) -> None:
    """Default behavioral Kuijk preset matches Python within <= 0.01%."""
    cfg = kuijk_1v25_preset()
    py_res = simulate_noise(cfg)
    ng_res = simulate_noise_ngspice(cfg, tmp_path / "behav")
    assert py_res["breakdown"] is None
    assert ng_res["breakdown"] is None
    _assert_noise_parity(py_res, ng_res, rtol=1.0e-4)


@pytest.mark.parametrize(
    ("preset_name", "preset_fn"),
    [
        ("kuijk", kuijk_1v25_preset),
        ("banba", banba_0v6_preset),
        ("brokaw", brokaw_1v22_preset),
        ("malcovati", malcovati_1v0_preset),
    ],
)
def test_physical_all_four_presets_parity_27c(
    tmp_path: Path,
    preset_name: str,
    preset_fn: object,
) -> None:
    """All 4 presets in physical mode at 27 C match Python within <= 0.1%."""
    cfg = with_physical_noise(preset_fn())
    py_res = simulate_noise(cfg)
    ng_res = simulate_noise_ngspice(cfg, tmp_path / preset_name)
    assert ng_res["breakdown"] is not None
    assert ng_res["breakdown"] == py_res["breakdown"]
    _assert_noise_parity(py_res, ng_res, rtol=1.0e-3)


def test_physical_mirror_q3_with_lp_pole_and_mirror_noise(tmp_path: Path) -> None:
    """Mirror-Q3 with en_lp_pole_hz=500 kHz and mirror noise matches Python <= 0.1%."""
    cfg = with_physical_noise(
        kuijk_1v25_preset(),
        has_output_bjt=True,
        en_lp_pole_hz=500.0e3,
        mirror_en_white_v_per_sqrt_hz=10.0e-9,
        mirror_en_flicker_1hz_v_per_sqrt_hz=80.0e-9,
    )
    py_res = simulate_noise(cfg)
    ng_res = simulate_noise_ngspice(cfg, tmp_path / "mirror_q3")
    assert ng_res["breakdown"] is not None
    assert ng_res["breakdown"]["noise_topology_mode"] == 2
    assert ng_res["breakdown"]["q3_psd"] > 0.0
    assert ng_res["breakdown"]["mirror_white_psd"] > 0.0
    assert ng_res["breakdown"]["mirror_flicker_1hz_psd"] > 0.0
    _assert_noise_parity(py_res, ng_res, rtol=1.0e-3)


def test_physical_high_temperature_125c_parity(tmp_path: Path) -> None:
    """High-temp (125 C) thermal and shot noise scaling matches Python within <= 0.1%."""
    cfg = with_physical_noise(kuijk_1v25_preset())
    py_27 = simulate_noise(cfg, temp_c=27.0)
    py_125 = simulate_noise(cfg, temp_c=125.0)
    ng_125 = simulate_noise_ngspice(cfg, tmp_path / "t125", temp_c=125.0)
    assert ng_125["breakdown"] is not None
    assert ng_125["breakdown"]["temp_c"] == pytest.approx(125.0)
    assert ng_125["en_white_v_per_sqrt_hz"] > py_27["en_white_v_per_sqrt_hz"]
    _assert_noise_parity(py_125, ng_125, rtol=1.0e-3)


def test_physical_disabled_noise_and_small_white_guard(tmp_path: Path) -> None:
    """Disabled physical noise yields zero spectrum; tiny white noise avoids negative Rwhite."""
    disabled = with_physical_noise(kuijk_1v25_preset(), enable_noise=False)
    ng_zero = simulate_noise_ngspice(disabled, tmp_path / "zero")
    assert np.all(ng_zero["en_v_per_sqrt_hz"] == 0.0)
    assert ng_zero["integrated_noise_v"] == 0.0
    assert ng_zero["breakdown"] is not None

    # Tiny opamp white noise + small R1 & high branch current -> ensure Rloop_w stays positive
    low_white = with_physical_noise(
        kuijk_1v25_preset(),
        opamp_en_white_v_per_sqrt_hz=1.0e-12,
        opamp_en_flicker_1hz_v_per_sqrt_hz=50.0e-9,
        r1_ohm=1.0,
        bjt_rb_ohm=0.0,
    )
    deck = render_noise_netlist(low_white, wrdata_name="low_w.wrdata")
    assert "Rloop_w n_loop_w 0 -" not in deck
    py_lw = simulate_noise(low_white)
    ng_lw = simulate_noise_ngspice(low_white, tmp_path / "low_white")
    _assert_noise_parity(py_lw, ng_lw, rtol=1.0e-3)


def test_standalone_reference_deck_noise_physical_cir(tmp_path: Path) -> None:
    """Standalone testbench/ngspice/noise_physical.cir runs cleanly and matches Python <= 0.1%."""
    repo_root = Path(__file__).resolve().parents[1]
    ref_deck = repo_root / "testbench" / "ngspice" / "noise_physical.cir"
    assert ref_deck.is_file()

    deck_copy = tmp_path / "noise_physical.cir"
    deck_copy.write_text(ref_deck.read_text(encoding="utf-8"), encoding="utf-8")

    completed = subprocess.run(
        [find_ngspice_executable(), "-b", deck_copy.name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    wrdata_path = tmp_path / "noise_physical.wrdata"
    assert wrdata_path.is_file()

    freq_hz, en = read_ngspice_wrdata_real(wrdata_path)
    py_res = simulate_noise(with_physical_noise(kuijk_1v25_preset()))
    py_en = py_res["en_v_per_sqrt_hz"]
    max_rel_err = float(np.max(np.abs(en - py_en) / np.maximum(py_en, 1.0e-30)))
    assert np.allclose(freq_hz, py_res["frequency_hz"], rtol=1.0e-6)
    assert max_rel_err <= 1.0e-3
