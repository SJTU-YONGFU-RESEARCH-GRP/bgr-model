"""Comprehensive P1 physics tests: curvature comp, R_TC2, finite beta, IBIAS, PVT, and 3-engine <= 0.1% parity."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bgr_model import (
    DEFAULT_PVT_CORNERS,
    DEFAULT_VDD_SCALES,
    BgrConfig,
    BgrTopology,
    alpha_f_at_t,
    banba_0v6_preset,
    beta_at_t,
    core_vref_at_t,
    curvature_compensated_preset,
    dc_ibias,
    dc_vref,
    get_preset,
    i_bias_at_t,
    i_ctat_at_t,
    i_ptat_at_t,
    kuijk_1v25_preset,
    malcovati_1v0_preset,
    out_scale_at_t,
    plot_pvt_envelope,
    ptat_gain_at_t,
    r1_factor_at_t,
    r2_factor_at_t,
    r3_factor_at_t,
    ratio_at_t,
    simulate_ibias_sweep,
    simulate_mismatch_over_temp,
    simulate_pvt_envelope,
    simulate_temp_sweep,
    v_curv_at_t,
    v_ib_err_at_t,
    zero_tc_ratio,
)
from bgr_model.compare import within_relative_tol
from bgr_model.ngspice_engine import (
    simulate_ibias_sweep_ngspice,
    simulate_temp_sweep_ngspice,
)
from bgr_model.spectre_engine import (
    SpectreNotFoundError,
    find_spectre_executable,
    simulate_ibias_sweep_spectre,
    simulate_temp_sweep_spectre,
    veriloga_source_path,
)

_SPECTRE_AVAILABLE = True
try:
    find_spectre_executable()
except SpectreNotFoundError:
    _SPECTRE_AVAILABLE = False


def _assert_zero_spectre_warnings(log_path: Path) -> None:
    """Assert Spectre compilation and simulation completed with 0 warnings."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    assert "0 warnings" in text.lower() or "warning" not in text.lower(), (
        f"Spectre emitted warnings in {log_path}:\n"
        + "\n".join(line for line in text.splitlines() if "warn" in line.lower())
    )
    assert "VACOMP-" not in text or "WARNING (VACOMP-" not in text, (
        f"VACOMP warning found in {log_path}"
    )


def _assert_no_ahdlsimdb(root: Path) -> None:
    """Assert no *ahdlSimDB* directories remain anywhere under ``root``."""
    leftovers = list(root.rglob("*ahdlSimDB*"))
    assert leftovers == [], f"Leftover ahdlSimDB directories found: {leftovers}"


def test_default_zero_backwards_compatibility_and_validation() -> None:
    """Existing presets default all new P1 fields to disabled/zero and reject invalid inputs."""
    for name in ("kuijk", "banba", "brokaw"):
        cfg = get_preset(name)
        assert cfg.r1_tc2_ppm_per_k2 == 0.0
        assert cfg.r2_tc2_ppm_per_k2 == 0.0
        assert cfg.r3_tc2_ppm_per_k2 == 0.0
        assert cfg.curv_comp_gain == 0.0
        assert cfg.beta_0 == 0.0
        assert cfg.r_base_err_ohm == 0.0
        assert cfg.ibias_ptat_frac == 1.0
        assert math.isinf(beta_at_t(cfg.t0_k, cfg))
        assert alpha_f_at_t(cfg.t0_k, cfg) == 1.0
        assert v_curv_at_t(cfg.t0_k + 40.0, cfg) == 0.0
        assert v_ib_err_at_t(cfg.t0_k + 40.0, cfg) == 0.0

    # Validation checks
    with pytest.raises(ValueError):
        BgrConfig(beta_0=-1.0)
    with pytest.raises(ValueError):
        BgrConfig(r_base_err_ohm=-10.0)
    with pytest.raises(ValueError):
        BgrConfig(ibias_ptat_frac=1.2)
    with pytest.raises(ValueError):
        BgrConfig(ibias_ptat_frac=-0.1)
    with pytest.raises(ValueError):
        BgrConfig(r1_tc2_ppm_per_k2=-200.0)


def test_curvature_compensation_zero_slope_and_tc_reduction() -> None:
    """Smooth V_curv(T) has V(T0)=0, dV/dT(T0)=0, and drops Kuijk TC from ~14 ppm/K to <2 ppm/K."""
    base = kuijk_1v25_preset()
    comp = replace(base, curv_comp_gain=1.0)

    t0 = comp.t0_k
    eps = 1.0e-3
    assert v_curv_at_t(t0, comp) == pytest.approx(0.0, abs=1e-15)
    dv_curv_dt0 = (v_curv_at_t(t0 + eps, comp) - v_curv_at_t(t0 - eps, comp)) / (2.0 * eps)
    assert abs(dv_curv_dt0) < 1.0e-10

    # Preserves Vref(T0) and exact zero first-order slope at T0
    assert core_vref_at_t(t0, comp) == pytest.approx(core_vref_at_t(t0, base), rel=1e-12)
    slope = (core_vref_at_t(t0 + eps, comp) - core_vref_at_t(t0 - eps, comp)) / (2.0 * eps)
    assert abs(slope) < 1.0e-10

    res_base = simulate_temp_sweep(base)
    res_comp = simulate_temp_sweep(comp)
    assert res_base["tc_box_ppm_per_k"] > 10.0
    assert res_comp["tc_box_ppm_per_k"] < 2.0


def test_resistor_tc2_quadratic_scaling() -> None:
    """Quadratic resistor TC2 preserves T0 value/slope while shifting extreme temperatures."""
    base = kuijk_1v25_preset()
    tc2_cfg = replace(
        base,
        r1_tc2_ppm_per_k2=0.5,
        r2_tc2_ppm_per_k2=1.5,
        r3_tc2_ppm_per_k2=-0.4,
    )
    t0 = tc2_cfg.t0_k
    t_hot = 125.0 + 273.15
    dt = t_hot - t0

    assert r1_factor_at_t(t_hot, tc2_cfg) == pytest.approx(
        1.0 + tc2_cfg.r1_tc_ppm_per_k * 1e-6 * dt + 0.5e-6 * dt * dt, rel=1e-12
    )
    assert r2_factor_at_t(t_hot, tc2_cfg) == pytest.approx(
        1.0 + tc2_cfg.r2_tc_ppm_per_k * 1e-6 * dt + 1.5e-6 * dt * dt, rel=1e-12
    )
    assert r3_factor_at_t(t_hot, tc2_cfg) == pytest.approx(
        1.0 + tc2_cfg.r3_tc_ppm_per_k * 1e-6 * dt - 0.4e-6 * dt * dt, rel=1e-12
    )
    assert core_vref_at_t(t0, tc2_cfg) == pytest.approx(core_vref_at_t(t0, base), rel=1e-12)
    assert ratio_at_t(t_hot, tc2_cfg) > ratio_at_t(t_hot, base)
    assert out_scale_at_t(t_hot, tc2_cfg) < out_scale_at_t(t_hot, base)
    assert abs(core_vref_at_t(t_hot, tc2_cfg) - core_vref_at_t(t_hot, base)) > 5.0e-3


def test_finite_beta_and_base_current_error_physics() -> None:
    """Finite beta(T) scales M_eff by alpha_f(T), adds V_ib_err(T), and keeps exact zero-TC solve."""
    base = replace(kuijk_1v25_preset(), vos_v=0.0)
    m0 = base.effective_r2_over_r1
    t0 = base.t0_k
    t_hot = 125.0 + 273.15

    # 1. Fixed drawn resistor ratio: beta_0=5 reduces M_eff by 5/6 and injects V_ib_err
    fixed_beta = replace(base, r2_over_r1=m0, beta_0=5.0, beta_xtb=1.5, r_base_err_ohm=10.0e3)
    assert beta_at_t(t0, fixed_beta) == pytest.approx(5.0, rel=1e-12)
    assert beta_at_t(t_hot, fixed_beta) == pytest.approx(5.0 * (t_hot / t0) ** 1.5, rel=1e-12)
    assert alpha_f_at_t(t0, fixed_beta) == pytest.approx(5.0 / 6.0, rel=1e-12)
    assert ptat_gain_at_t(t0, fixed_beta) == pytest.approx(m0 * (5.0 / 6.0), rel=1e-12)
    assert v_ib_err_at_t(t0, fixed_beta) == pytest.approx(
        (fixed_beta.i_branch_a / 5.0) * 10.0e3, rel=1e-12
    )
    assert dc_vref(fixed_beta) < dc_vref(base)

    # 2. Auto zero-TC ratio with finite beta_0 & r_base_err_ohm preserves dV_bgr/dT(T0) == 0
    auto_beta = replace(
        kuijk_1v25_preset(),
        beta_0=5.0,
        beta_xtb=1.5,
        r_base_err_ohm=10.0e3,
        vos_v=2.0e-3,
    )
    assert zero_tc_ratio(auto_beta) == pytest.approx(auto_beta.effective_r2_over_r1, rel=1e-12)
    eps = 1.0e-3
    slope = (core_vref_at_t(t0 + eps, auto_beta) - core_vref_at_t(t0 - eps, auto_beta)) / (
        2.0 * eps
    )
    assert abs(slope) < 1.0e-10


def test_ibias_ptat_ctat_blend_and_gating() -> None:
    """Physical IPTAT/ICTAT/IBIAS currents follow T, VBE(T), resistor TCs, and EN/POR/rail gating."""
    base = curvature_compensated_preset()
    t0 = base.t0_k
    t_cold = -40.0 + 273.15
    t_hot = 125.0 + 273.15

    assert i_ptat_at_t(t0, base) == pytest.approx(base.i_branch_a, rel=1e-12)
    assert i_ctat_at_t(t0, base) == pytest.approx(base.i_branch_a, rel=1e-12)
    assert i_bias_at_t(t0, base) == pytest.approx(base.i_branch_a, rel=1e-12)

    # PTAT rises with temperature; CTAT falls with temperature
    assert i_ptat_at_t(t_hot, base) > i_ptat_at_t(t0, base) > i_ptat_at_t(t_cold, base)
    assert i_ctat_at_t(t_hot, base) < i_ctat_at_t(t0, base) < i_ctat_at_t(t_cold, base)

    # Blended ZTC has much lower TC than pure PTAT or pure CTAT
    res_ptat = simulate_ibias_sweep(replace(base, ibias_ptat_frac=1.0))
    res_ctat = simulate_ibias_sweep(replace(base, ibias_ptat_frac=0.0))
    res_blend = simulate_ibias_sweep(replace(base, ibias_ptat_frac=0.55))
    assert res_blend["ibias_tc_ppm_per_k"] < 0.3 * res_ptat["ibias_tc_ppm_per_k"]
    assert res_blend["ibias_tc_ppm_per_k"] < 0.3 * res_ctat["ibias_tc_ppm_per_k"]

    # EN/POR and low-VDD rail gating
    assert dc_ibias(base, enabled=False) == 0.0
    assert dc_ibias(base, por_high=True) == 0.0
    v_low = 0.25 * base.vdd_nom_v
    assert dc_ibias(base, vdd_v=v_low) == pytest.approx(0.5 * base.i_branch_a, rel=1e-12)


def test_curvature_compensated_preset_metadata_and_tc() -> None:
    """4th preset (malcovati/curvature) delivers ~1.0 V with TC < 3 ppm/K."""
    c1 = curvature_compensated_preset()
    c2 = malcovati_1v0_preset()
    c3 = get_preset("malcovati")
    c4 = get_preset("curvature")
    assert c1 == c2 == c3 == c4
    assert c1.topology == BgrTopology.MALCOVATI
    assert c1.curv_comp_gain > 0.0
    assert c1.r1_tc2_ppm_per_k2 != 0.0
    assert c1.beta_0 > 0.0

    res = simulate_temp_sweep(c1)
    assert res["vref_at_t0_v"] == pytest.approx(1.00, abs=0.01)
    assert res["tc_box_ppm_per_k"] < 3.0


def test_three_engine_parity_p1_physics_le_0p1_pct(tmp_path: Path) -> None:
    """Python, native ngspice, and native Spectre agree within <= 0.1% for all P1 physics."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")
    if not _SPECTRE_AVAILABLE:
        pytest.skip("Cadence Spectre not installed")

    # Verify 5-pin module signature remains intact alongside 6-pin companion
    va_text = veriloga_source_path().read_text(encoding="utf-8")
    assert "module configurable_bgr(vref, vdd, vss, en, por);" in va_text
    assert "module configurable_bgr_ibias(vref, ibias, vdd, vss, en, por);" in va_text

    # Case A: 4th preset (Malcovati curvature-compensated + R_TC2 + finite beta_0 + r_base_err)
    # Case B: Fixed resistor ratio with strong R_TC2, low beta_0=5, large r_base_err, curv comp
    k_base = kuijk_1v25_preset()
    strong_p1 = replace(
        k_base,
        r2_over_r1=k_base.effective_r2_over_r1,
        r1_tc2_ppm_per_k2=-0.8,
        r2_tc2_ppm_per_k2=0.6,
        r3_tc2_ppm_per_k2=0.4,
        curv_comp_gain=0.85,
        beta_0=5.0,
        beta_xtb=1.5,
        r_base_err_ohm=15.0e3,
    )

    for label, cfg in (("malcovati", curvature_compensated_preset()), ("strong_p1", strong_p1)):
        out = tmp_path / label
        py_res = simulate_temp_sweep(cfg)
        ng_res = simulate_temp_sweep_ngspice(cfg, out)
        sp_res = simulate_temp_sweep_spectre(cfg, out)

        # Verify lin=max(points-1, 1) fix yields exact point counts across all 3 engines
        assert len(py_res["temp_c"]) == cfg.sweep.temp_points
        assert len(ng_res["temp_c"]) == cfg.sweep.temp_points
        assert len(sp_res["temp_c"]) == cfg.sweep.temp_points

        for key in ("vref_at_t0_v", "vref_min_v", "vref_max_v", "tc_box_ppm_per_k"):
            assert within_relative_tol(py_res[key], ng_res[key], rtol=1.0e-3), (
                f"{label} ngspice {key}: py={py_res[key]} vs ng={ng_res[key]}"
            )
            assert within_relative_tol(py_res[key], sp_res[key], rtol=1.0e-3), (
                f"{label} spectre {key}: py={py_res[key]} vs sp={sp_res[key]}"
            )

        # Pointwise curve parity <= 0.1%
        max_rel_ng = float(np.max(np.abs(ng_res["vref_v"] - py_res["vref_v"]) / py_res["vref_v"]))
        max_rel_sp = float(np.max(np.abs(sp_res["vref_v"] - py_res["vref_v"]) / py_res["vref_v"]))
        assert max_rel_ng <= 1.0e-3
        assert max_rel_sp <= 1.0e-3

        if label == "malcovati":
            assert py_res["tc_box_ppm_per_k"] < 3.0
            assert ng_res["tc_box_ppm_per_k"] < 3.0
            assert sp_res["tc_box_ppm_per_k"] < 3.0

        _assert_zero_spectre_warnings(out / "logs" / "spectre" / "temp_sweep.log")
        _assert_no_ahdlsimdb(out)


@pytest.mark.parametrize("ptat_frac", [1.0, 0.6, 0.0])
def test_three_engine_parity_ibias_6pin_le_0p1_pct(tmp_path: Path, ptat_frac: float) -> None:
    """6-pin configurable_bgr_ibias matches Python and ngspice within <= 0.1% for PTAT/blend/CTAT."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")
    if not _SPECTRE_AVAILABLE:
        pytest.skip("Cadence Spectre not installed")

    cfg = replace(curvature_compensated_preset(), ibias_ptat_frac=ptat_frac)
    out = tmp_path / f"ibias_{str(ptat_frac).replace('.', 'p')}"

    py_res = simulate_ibias_sweep(cfg)
    ng_res = simulate_ibias_sweep_ngspice(cfg, out)
    sp_res = simulate_ibias_sweep_spectre(cfg, out)

    assert len(py_res["temp_c"]) == len(ng_res["temp_c"]) == len(sp_res["temp_c"])

    for key in ("ibias_at_t0_a", "ibias_min_a", "ibias_max_a", "ibias_tc_ppm_per_k"):
        assert within_relative_tol(py_res[key], ng_res[key], rtol=1.0e-3), (
            f"ibias ngspice {key}: py={py_res[key]} vs ng={ng_res[key]}"
        )
        assert within_relative_tol(py_res[key], sp_res[key], rtol=1.0e-3), (
            f"ibias spectre {key}: py={py_res[key]} vs sp={sp_res[key]}"
        )

    max_rel_ng = float(np.max(np.abs(ng_res["ibias_a"] - py_res["ibias_a"]) / py_res["ibias_a"]))
    max_rel_sp = float(np.max(np.abs(sp_res["ibias_a"] - py_res["ibias_a"]) / py_res["ibias_a"]))
    assert max_rel_ng <= 1.0e-3
    assert max_rel_sp <= 1.0e-3

    # Also verify Vref output from 6-pin module matches Python <= 0.1%
    max_vref_sp = float(np.max(np.abs(sp_res["vref_v"] - py_res["vref_v"]) / py_res["vref_v"]))
    assert max_vref_sp <= 1.0e-3

    _assert_zero_spectre_warnings(out / "logs" / "spectre" / "ibias_sweep.log")
    _assert_no_ahdlsimdb(out)


def test_pvt_corner_envelope_and_cli_script(tmp_path: Path) -> None:
    """PVT corner envelope sweeps 5 corners x 3 VDD scales x T, computes metrics, and plots SVG."""
    for cfg in (kuijk_1v25_preset(), curvature_compensated_preset()):
        env = simulate_pvt_envelope(cfg)
        assert len(env["corners"]) == len(DEFAULT_PVT_CORNERS) == 5
        assert len(env["vdd_scales"]) == len(DEFAULT_VDD_SCALES) == 3
        assert len(env["cases"]) == 15
        assert env["vref_min"] < env["vref_nom_v"] < env["vref_max"]
        assert env["worst_tc_ppm_per_k"] > 0.0
        assert 0.1 < env["total_accuracy_pct"] < 15.0
        assert np.all(env["vref_env_min_v"] <= env["vref_tt_v"] + 1e-12)
        assert np.all(env["vref_tt_v"] <= env["vref_env_max_v"] + 1e-12)

        svg_path = plot_pvt_envelope(env, tmp_path / f"{cfg.topology.value}_pvt_envelope.svg")
        assert svg_path.is_file()
        svg_text = svg_path.read_text(encoding="utf-8")
        assert "<svg" in svg_text

    # Test scripts/run_pvt.py end-to-end CLI execution
    repo_root = Path(__file__).resolve().parents[1]
    cli_out = tmp_path / "cli_pvt"
    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_pvt.py"),
            "--preset",
            "malcovati",
            "--output-dir",
            str(cli_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (cli_out / "pvt_envelope.csv").is_file()
    assert (cli_out / "pvt_envelope.svg").is_file()
    assert (cli_out / "PVT_REPORT.md").is_file()
    metrics_payload = json.loads((cli_out / "bgr_metrics.json").read_text(encoding="utf-8"))
    assert "pvt" in metrics_payload
    assert metrics_payload["pvt"]["num_cases"] == 15
    assert metrics_payload["pvt"]["vref_min"] < metrics_payload["pvt"]["vref_max"]
    assert metrics_payload["pvt"]["total_accuracy_pct"] > 0.0


def test_post_trim_mismatch_over_temp() -> None:
    """Post-trim multi-temp MC locks 27C 7-bit trim code and evaluates full-temp TC and error."""
    banba = banba_0v6_preset()
    mc_3pt = simulate_mismatch_over_temp(banba, temps_c=(-40.0, 27.0, 125.0))
    assert mc_3pt["n_samples"] == 32
    assert len(mc_3pt["temp_c"]) == 3
    assert mc_3pt["vref_trimmed_matrix_v"].shape == (32, 3)
    assert mc_3pt["sigma_trimmed_t0_mv"] < 0.3
    assert mc_3pt["tc_max_ppm_per_k"] >= mc_3pt["tc_mean_ppm_per_k"] > 0.0
    assert mc_3pt["tc_sigma_ppm_per_k"] > 0.0
    assert mc_3pt["worst_case_err_mv"] >= mc_3pt["sigma_trimmed_t0_mv"]
    assert mc_3pt["worst_case_err_pct"] > 0.0

    # Curvature-compensated preset achieves lower mean post-trim TC than uncompensated Kuijk
    mc_kuijk = simulate_mismatch_over_temp(kuijk_1v25_preset())
    mc_malc = simulate_mismatch_over_temp(curvature_compensated_preset())
    assert mc_malc["tc_mean_ppm_per_k"] < mc_kuijk["tc_mean_ppm_per_k"]
    assert mc_malc["vref_trimmed_matrix_v"].shape[0] == 32
    assert mc_malc["sigma_trimmed_t0_mv"] < 0.5
