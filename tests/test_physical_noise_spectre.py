"""Live Spectre Verilog-A two-path physical noise parity and zero-regression tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from bgr_model import (
    BgrConfig,
    banba_0v6_preset,
    brokaw_1v22_preset,
    kuijk_1v25_preset,
    malcovati_1v0_preset,
    noise_topology_mode,
    simulate_noise,
    with_physical_noise,
)
from bgr_model.compare import within_relative_tol
from bgr_model.spectre_engine import (
    render_spectre_deck,
    simulate_noise_spectre,
    veriloga_source_path,
)


def _spectre_available() -> bool:
    return (
        shutil.which("spectre") is not None
        or Path("/eda/cadence/SPECTRE241/tools/bin/spectre").is_file()
        or Path("/eda/cadence/SPECTRE231/tools/bin/spectre").is_file()
    )


def _assert_noise_parity(
    cfg: BgrConfig,
    work_dir: Path,
    *,
    temp_c: float | None = None,
    rtol: float = 0.001,
) -> None:
    """Run Python and live Spectre noise sweeps and assert scalar + pointwise parity."""
    py_res = simulate_noise(cfg, temp_c=temp_c)
    sp_res = simulate_noise_spectre(cfg, work_dir, temp_c=temp_c)

    assert sp_res["source"] == "spectre"
    assert len(sp_res["frequency_hz"]) == len(py_res["frequency_hz"])
    assert np.allclose(sp_res["frequency_hz"], py_res["frequency_hz"], rtol=1e-6, atol=0.0)
    assert np.allclose(sp_res["en_v_per_sqrt_hz"], py_res["en_v_per_sqrt_hz"], rtol=rtol, atol=0.0)

    for key in (
        "en_1hz_v_per_sqrt_hz",
        "en_white_v_per_sqrt_hz",
        "flicker_corner_hz",
        "integrated_noise_v",
    ):
        assert within_relative_tol(py_res[key], sp_res[key], rtol=rtol), (
            f"{key} mismatch: py={py_res[key]:.6g}, sp={sp_res[key]:.6g}"
        )

    if cfg.noise.is_physical:
        assert sp_res["breakdown"] is not None
        assert sp_res["breakdown"] == py_res["breakdown"]
    else:
        assert sp_res["breakdown"] is None

    assert list(work_dir.rglob("*ahdlSimDB*")) == []


def test_veriloga_and_deck_physical_noise_contract() -> None:
    """Verilog-A exposes physical noise params on both modules and reference deck exists."""
    va_text = veriloga_source_path().read_text(encoding="utf-8")
    for token in (
        "NOISE_MODE",
        "NOISE_TOPO_MODE",
        "EN_OP_WHITE_V_PER_SQRT_HZ",
        "EN_OP_FLICKER_1HZ_V_PER_SQRT_HZ",
        "R1_OHM",
        "BJT_RB_OHM",
        "EN_MIRROR_WHITE_V_PER_SQRT_HZ",
        "EN_MIRROR_FLICKER_1HZ_V_PER_SQRT_HZ",
        "NOISE_LOOP_BW_HZ",
        "n_noi_loop",
        "n_noi_loop_lp",
        "n_noi_dir",
    ):
        assert va_text.count(token) >= 2, f"expected {token} in both VA modules"

    cfg = with_physical_noise(kuijk_1v25_preset())
    deck = render_spectre_deck(cfg, bench="noise", temp_c=125.0)
    assert "temp=125" in deck
    assert "NOISE_MODE=1" in deck
    assert "NOISE_TOPO_MODE=0" in deck

    ref_scs = Path(__file__).resolve().parents[1] / "testbench" / "spectre" / "noise_physical.scs"
    assert ref_scs.is_file()
    ref_text = ref_scs.read_text(encoding="utf-8")
    assert 'ahdl_include "../../veriloga/configurable_bgr.va"' in ref_text
    assert "NOISE_MODE=1" in ref_text


@pytest.mark.skipif(not _spectre_available(), reason="Cadence Spectre not available")
def test_spectre_behavioral_zero_regression(tmp_path: Path) -> None:
    """Default Kuijk behavioral noise matches Python within <= 0.01%."""
    cfg = kuijk_1v25_preset()
    assert not cfg.noise.is_physical
    _assert_noise_parity(cfg, tmp_path / "beh_kuijk", rtol=1e-4)
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []


@pytest.mark.skipif(not _spectre_available(), reason="Cadence Spectre not available")
@pytest.mark.parametrize(
    ("name", "preset_fn", "expected_topo_mode"),
    [
        ("kuijk", kuijk_1v25_preset, 0),
        ("banba", banba_0v6_preset, 1),
        ("brokaw", brokaw_1v22_preset, 0),
        ("malcovati", malcovati_1v0_preset, 1),
    ],
)
def test_spectre_physical_noise_four_presets_27c(
    tmp_path: Path,
    name: str,
    preset_fn,
    expected_topo_mode: int,
) -> None:
    """All four presets match Python physical noise within <= 0.1% at 27 C."""
    cfg = with_physical_noise(preset_fn())
    assert noise_topology_mode(cfg) == expected_topo_mode
    _assert_noise_parity(cfg, tmp_path / f"phys_{name}", rtol=0.001)
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []


@pytest.mark.skipif(not _spectre_available(), reason="Cadence Spectre not available")
def test_spectre_physical_noise_mirror_q3_lp_and_high_temp(tmp_path: Path) -> None:
    """Mirror-Q3 (mode 2) with output LP pole + mirror noise and 125 C match Python <= 0.1%."""
    mirror_cfg = with_physical_noise(
        kuijk_1v25_preset(),
        has_output_bjt=True,
        en_lp_pole_hz=500.0e3,
        mirror_en_white_v_per_sqrt_hz=9.0e-9,
        mirror_en_flicker_1hz_v_per_sqrt_hz=75.0e-9,
    )
    assert noise_topology_mode(mirror_cfg) == 2
    _assert_noise_parity(mirror_cfg, tmp_path / "phys_mirror_q3", rtol=0.001)

    hot_cfg = with_physical_noise(malcovati_1v0_preset())
    _assert_noise_parity(hot_cfg, tmp_path / "phys_hot_125c", temp_c=125.0, rtol=0.001)

    assert list(tmp_path.rglob("*ahdlSimDB*")) == []


@pytest.mark.skipif(not _spectre_available(), reason="Cadence Spectre not available")
def test_spectre_r1_sub_1hz_pole_and_narrow_bw(tmp_path: Path) -> None:
    """R1 #1/#2: sub-1Hz positive poles are not clamped to 1 Hz and narrow 500 Hz BW matches."""
    sub_hz_cfg = with_physical_noise(
        kuijk_1v25_preset(),
        loop_bw_hz=0.1,
        en_lp_pole_hz=0.2,
    )
    _assert_noise_parity(sub_hz_cfg, tmp_path / "phys_sub_1hz", rtol=0.001)

    narrow_cfg = with_physical_noise(kuijk_1v25_preset(), loop_bw_hz=500.0)
    _assert_noise_parity(narrow_cfg, tmp_path / "phys_narrow_500hz", rtol=0.001)

    assert list(tmp_path.rglob("*ahdlSimDB*")) == []
