"""Native engine, parser, ahdlSimDB cleanup, and <= 0.1% cross-engine parity tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from bgr_model import (
    banba_0v6_preset,
    brokaw_1v22_preset,
    compare_engine_metrics,
    kuijk_1v25_preset,
    simulate_dropout,
    simulate_line_reg,
    simulate_load_reg,
    simulate_noise,
    simulate_psrr,
    simulate_startup,
    simulate_temp_sweep,
)
from bgr_model.compare import within_relative_tol
from bgr_model.core import dc_vref
from bgr_model.io import (
    extract_psf_complex_trace,
    extract_psf_real_trace,
    read_ngspice_wrdata_complex,
    read_ngspice_wrdata_real,
)
from bgr_model.ngspice_engine import (
    NgspiceNotFoundError,
    find_ngspice_executable,
    simulate_dropout_ngspice,
    simulate_line_reg_ngspice,
    simulate_load_reg_ngspice,
    simulate_noise_ngspice,
    simulate_psrr_ngspice,
    simulate_startup_ngspice,
    simulate_temp_sweep_ngspice,
)
from bgr_model.spectre_engine import (
    cleanup_ahdl_sim_db,
    render_spectre_deck,
    simulate_dropout_spectre,
    simulate_temp_sweep_spectre,
    veriloga_source_path,
)


def _spectre_available() -> bool:
    return (
        shutil.which("spectre") is not None
        or Path("/eda/cadence/SPECTRE241/tools/bin/spectre").is_file()
        or Path("/eda/cadence/SPECTRE231/tools/bin/spectre").is_file()
    )


def test_ngspice_discovery_and_parsers(tmp_path: Path) -> None:
    """ngspice wrdata real/complex parsers read real simulator formats accurately."""
    if shutil.which("ngspice") is None:
        with pytest.raises(NgspiceNotFoundError):
            find_ngspice_executable()
    else:
        assert find_ngspice_executable()

    real_file = tmp_path / "dc.wrdata"
    real_file.write_text("-40.0 1.249\n27.0 1.250\n125.0 1.248\n", encoding="utf-8")
    x, y = read_ngspice_wrdata_real(real_file)
    assert np.allclose(x, [-40.0, 27.0, 125.0])
    assert np.allclose(y, [1.249, 1.250, 1.248])

    ac_file = tmp_path / "ac.wrdata"
    ac_file.write_text("1.0 1.0e-3 -1.0e-6\n1e6 1.0e-1 0.0\n", encoding="utf-8")
    f, z = read_ngspice_wrdata_complex(ac_file)
    assert np.allclose(f, [1.0, 1.0e6])
    assert abs(z[0] - (1.0e-3 - 1.0e-6j)) < 1e-12


def test_spectre_psf_parsers_and_ahdlsimdb_cleanup(tmp_path: Path) -> None:
    """PSFASCII real/complex parsers and automatic ahdlSimDB cleanup work cleanly."""
    dc_psf = tmp_path / "dc1.dc"
    dc_psf.write_text(
        'HEADER\n"PSFversion" "1.00"\nVALUE\n'
        '"temp" -40.0\n"vref" 1.249\n'
        '"temp" 27.0\n"vref" 1.250\nEND\n',
        encoding="utf-8",
    )
    t, v = extract_psf_real_trace(dc_psf, sweep_key="temp", signal_key="vref")
    assert np.allclose(t, [-40.0, 27.0])
    assert np.allclose(v, [1.249, 1.250])

    ac_psf = tmp_path / "ac1.ac"
    ac_psf.write_text(
        'HEADER\nVALUE\n"freq" 1.0\n"vref" (1.0e-3 -2.0e-6)\n'
        '"freq" 1e6\n"vref" (9.9e-2 1.0e-3)\nEND\n',
        encoding="utf-8",
    )
    f, z = extract_psf_complex_trace(ac_psf, sweep_key="freq", signal_key="vref")
    assert np.allclose(f, [1.0, 1.0e6])
    assert z[0] == pytest.approx(1.0e-3 - 2.0e-6j)

    # Verify automatic ahdlSimDB cleanup
    db1 = tmp_path / "temp_sweep.ahdlSimDB"
    db2 = tmp_path / "ahdlSimDB"
    db1.mkdir()
    (db1 / "cached.o").write_text("obj", encoding="utf-8")
    db2.mkdir()
    removed = cleanup_ahdl_sim_db(tmp_path)
    assert removed == 2
    assert not db1.exists() and not db2.exists()


def test_spectre_deck_rendering_all_7_benches() -> None:
    """All 7 Spectre decks reference the 5-pin configurable_bgr.va cleanly."""
    cfg = kuijk_1v25_preset()
    assert veriloga_source_path().is_file()
    va_text = veriloga_source_path().read_text(encoding="utf-8")
    assert "module configurable_bgr(vref, vdd, vss, en, por);" in va_text
    assert 'analysis("tran")' in va_text
    assert "n_noi" in va_text
    benches = ("temp_sweep", "line_reg", "load_reg", "dropout_sweep", "psrr", "noise", "startup")
    non_load = (
        "temp_sweep",
        "line_reg",
        "dropout_sweep",
        "psrr",
        "noise",
        "startup",
        "trim_sweep",
    )
    for bench in benches:
        deck = render_spectre_deck(cfg, bench=bench)
        assert "configurable_bgr" in deck
        assert "ahdl_include" in deck
    for bench in non_load:
        deck = render_spectre_deck(cfg, bench=bench)
        assert "Rload (vref 0) resistor r=1e12" in deck
    assert f"lin={cfg.sweep.temp_points - 1}" in render_spectre_deck(cfg, bench="temp_sweep")
    assert f"lin={cfg.sweep.vdd_points - 1}" in render_spectre_deck(cfg, bench="line_reg")
    assert f"lin={cfg.sweep.i_load_points - 1}" in render_spectre_deck(cfg, bench="load_reg")
    assert f"lin={cfg.sweep.vdd_dropout_points - 1}" in render_spectre_deck(
        cfg, bench="dropout_sweep"
    )


@pytest.mark.parametrize("preset_name", ["kuijk", "banba", "brokaw"])
def test_ngspice_native_all_7_benches_parity(tmp_path: Path, preset_name: str) -> None:
    """All 7 native ngspice benches run without replay and match Python within <= 0.1%."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")
    presets = {
        "kuijk": kuijk_1v25_preset,
        "banba": banba_0v6_preset,
        "brokaw": brokaw_1v22_preset,
    }
    cfg = presets[preset_name]()
    out = tmp_path / preset_name

    # 1. Temp sweep
    py_t = simulate_temp_sweep(cfg)
    ng_t = simulate_temp_sweep_ngspice(cfg, out)
    assert ng_t["source"] == "ngspice"
    assert within_relative_tol(py_t["vref_at_t0_v"], ng_t["vref_at_t0_v"], rtol=0.001)
    assert within_relative_tol(py_t["tc_box_ppm_per_k"], ng_t["tc_box_ppm_per_k"], rtol=0.001)

    # 2. Line reg
    py_ln = simulate_line_reg(cfg)
    ng_ln = simulate_line_reg_ngspice(cfg, out)
    assert within_relative_tol(py_ln["line_reg_v_per_v"], ng_ln["line_reg_v_per_v"], rtol=0.001)
    assert within_relative_tol(py_ln["vref_at_vdd_nom_v"], ng_ln["vref_at_vdd_nom_v"], rtol=0.001)

    # 3. Load reg
    py_ld = simulate_load_reg(cfg)
    ng_ld = simulate_load_reg_ngspice(cfg, out)
    assert within_relative_tol(py_ld["load_reg_v_per_a"], ng_ld["load_reg_v_per_a"], rtol=0.001)

    # 4. Dropout
    py_do = simulate_dropout(cfg)
    ng_do = simulate_dropout_ngspice(cfg, out)
    assert within_relative_tol(py_do["vdd_dropout_v"], ng_do["vdd_dropout_v"], rtol=0.001)
    assert within_relative_tol(py_do["dropout_v"], ng_do["dropout_v"], rtol=0.001)

    # 5. PSRR
    py_ps = simulate_psrr(cfg)
    ng_ps = simulate_psrr_ngspice(cfg, out)
    assert within_relative_tol(py_ps["psrr_dc_db"], ng_ps["psrr_dc_db"], rtol=0.001)
    assert within_relative_tol(py_ps["psrr_1khz_db"], ng_ps["psrr_1khz_db"], rtol=0.001)
    assert within_relative_tol(py_ps["psrr_1mhz_db"], ng_ps["psrr_1mhz_db"], rtol=0.001)

    # 6. Noise
    py_n = simulate_noise(cfg)
    ng_n = simulate_noise_ngspice(cfg, out)
    assert within_relative_tol(
        py_n["en_white_v_per_sqrt_hz"], ng_n["en_white_v_per_sqrt_hz"], rtol=0.001
    )
    assert within_relative_tol(py_n["flicker_corner_hz"], ng_n["flicker_corner_hz"], rtol=0.001)
    assert within_relative_tol(py_n["integrated_noise_v"], ng_n["integrated_noise_v"], rtol=0.001)

    # 7. Startup
    py_st = simulate_startup(cfg)
    ng_st = simulate_startup_ngspice(cfg, out)
    assert ng_st["settled"] is True
    assert within_relative_tol(py_st["vref_final_v"], ng_st["vref_final_v"], rtol=0.001)
    assert within_relative_tol(py_st["t_settle_s"], ng_st["t_settle_s"], rtol=0.001)


def test_ngspice_dropout_monotonic_and_pointwise_accurate(tmp_path: Path) -> None:
    """Regression #7: ngspice dropout sweep is monotone with tight tolerances (no knee bump)."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")
    cfg = kuijk_1v25_preset()
    ng_do = simulate_dropout_ngspice(cfg, tmp_path / "do")
    vdd = ng_do["vdd_v"]
    vref = ng_do["vref_v"]
    assert np.all(np.diff(vref) >= -1.0e-9)
    py_pointwise = np.array([dc_vref(cfg, vdd_v=float(v)) for v in vdd], dtype=np.float64)
    assert float(np.max(np.abs(vref - py_pointwise))) < 1.0e-6


def test_ngspice_dropout_psrr_matches_python(tmp_path: Path) -> None:
    """Dropout-region AC PSRR matches between Python and ngspice at 1.6 V and 1.0 V."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")
    cfg = kuijk_1v25_preset()
    for vdd_op in (1.6, 1.0):
        py_ps = simulate_psrr(cfg, vdd_v=vdd_op)
        ng_ps = simulate_psrr_ngspice(cfg, tmp_path / f"psrr_{vdd_op}", vdd_v=vdd_op)
        assert abs(py_ps["psrr_dc_db"] - ng_ps["psrr_dc_db"]) < 0.05
        assert abs(py_ps["psrr_1mhz_db"] - ng_ps["psrr_1mhz_db"]) < 0.05


@pytest.mark.skipif(not _spectre_available(), reason="Cadence Spectre not available")
def test_spectre_live_smoke_temp_and_dropout(tmp_path: Path) -> None:
    """Live Spectre smoke check verifies temp_sweep and dropout match Python within <= 0.1%."""
    cfg = kuijk_1v25_preset()
    py_t = simulate_temp_sweep(cfg)
    sp_t = simulate_temp_sweep_spectre(cfg, tmp_path / "sp")
    assert sp_t["source"] == "spectre"
    assert within_relative_tol(py_t["vref_at_t0_v"], sp_t["vref_at_t0_v"], rtol=0.001)
    assert within_relative_tol(py_t["tc_box_ppm_per_k"], sp_t["tc_box_ppm_per_k"], rtol=0.001)

    py_do = simulate_dropout(cfg)
    sp_do = simulate_dropout_spectre(cfg, tmp_path / "sp")
    assert sp_do["source"] == "spectre"
    assert within_relative_tol(py_do["vdd_dropout_v"], sp_do["vdd_dropout_v"], rtol=0.001)
    assert within_relative_tol(py_do["dropout_v"], sp_do["dropout_v"], rtol=0.001)
    assert list((tmp_path / "sp").rglob("*ahdlSimDB*")) == []


def test_archived_three_engine_parity_when_present() -> None:
    """Verify <= 0.1% parity across archived outputs/{kuijk,banba,brokaw} and root outputs/."""
    outputs = Path(__file__).resolve().parents[1] / "outputs"
    engines = ("python", "ngspice", "spectre")
    candidates = [outputs, outputs / "kuijk", outputs / "banba", outputs / "brokaw"]
    checked = 0
    for root in candidates:
        if not all((root / e / "bgr_metrics.json").is_file() for e in engines):
            continue
        result = compare_engine_metrics(root, rtol=0.001)
        assert result.engines_compared == engines
        assert len(result.rows) >= 24
        assert result.passed, f"{root} parity failed: {[r for r in result.rows if not r.passed]}"
        checked += 1
    if checked == 0:
        pytest.skip("Three-engine archived outputs not generated yet.")
