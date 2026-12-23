"""P1 tests: Brokaw, trim/stability/mismatch benches, bridge_vref, and POR deadlock escape."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bgr_model import (
    TRIM_QUAL_SPEC,
    BgrTopology,
    banba_0v6_preset,
    brokaw_1v22_preset,
    core_vref_at_t,
    dc_vref,
    evaluate_vref_poly,
    export_vref_json,
    fit_bgr_to_vref_dict,
    get_preset,
    kuijk_1v25_preset,
    ptat_gain_at_t,
    quiescent_current_a,
    return_ratio_from_measured,
    simulate_mismatch,
    simulate_por_deadlock_escape,
    simulate_stability,
    simulate_temp_sweep,
    simulate_trim_sweep,
    to_vref_config,
    unwrap_phase_deg,
    zero_tc_ratio,
)
from bgr_model.bridge_vref import DEFAULT_VREF_MODEL_SRC
from bgr_model.compare import within_relative_tol
from bgr_model.ngspice_engine import (
    simulate_mismatch_ngspice,
    simulate_por_deadlock_escape_ngspice,
    simulate_stability_ngspice,
    simulate_trim_sweep_ngspice,
)
from bgr_model.spectre_engine import (
    render_deadlock_escape_spectre_deck,
    render_mismatch_spectre_deck,
    render_spectre_deck,
)
from bgr_model.startup import build_deadlock_escape_result


def test_brokaw_preset_physics_and_half_resistor_ratio() -> None:
    """Brokaw preset uses PTAT_GAIN_MULT=2, halving physical R2/R1 vs Kuijk at zero-TC."""
    brokaw = get_preset("brokaw")
    assert brokaw == brokaw_1v22_preset()
    assert brokaw.topology == BgrTopology.BROKAW
    assert brokaw.ptat_gain_mult == 2.0
    assert dc_vref(brokaw) == pytest.approx(1.222, abs=0.01)

    # Comparing identical silicon parameters: Brokaw R2/R1 is exactly half of Kuijk R2/R1
    k_ref = kuijk_1v25_preset()
    b_same_si = replace(k_ref, topology=BgrTopology.BROKAW)
    assert zero_tc_ratio(b_same_si) == pytest.approx(0.5 * zero_tc_ratio(k_ref), rel=1e-12)
    assert ptat_gain_at_t(b_same_si.t0_k, b_same_si) == pytest.approx(
        ptat_gain_at_t(k_ref.t0_k, k_ref), rel=1e-12
    )
    assert core_vref_at_t(b_same_si.t0_k, b_same_si) == pytest.approx(
        core_vref_at_t(k_ref.t0_k, k_ref), rel=1e-12
    )

    t_res = simulate_temp_sweep(brokaw)
    assert 1.0 < t_res["tc_box_ppm_per_k"] < 30.0


def test_trim_bench_linear_and_bowed_inl_dnl() -> None:
    """7-bit R3out trim computes monotonic step size and accurate INL/DNL with bowing."""
    cfg = banba_0v6_preset()
    res = simulate_trim_sweep(cfg)
    assert res["num_codes"] == 128
    assert res["is_monotonic"] is True
    assert res["dnl_max_lsb"] == pytest.approx(0.0, abs=1e-9)
    assert res["inl_max_lsb"] == pytest.approx(0.0, abs=1e-9)
    assert res["step_mean_mv"] == pytest.approx(
        res["trim_span_v"] * 1.0e3 / 127.0, rel=1e-9
    )

    bowed = replace(cfg, trim_bow_frac=1.0e-3)
    res_b = simulate_trim_sweep(bowed)
    assert res_b["is_monotonic"] is True
    assert res_b["inl_max_lsb"] > 0.5
    assert res_b["dnl_max_lsb"] > 0.01


def test_stability_negative_sign_convention_and_phase_unwrap() -> None:
    """Stability applies T=-Vret/Vinj, unwraps past -180 deg, and extracts UGF/PM/GM."""
    # Verify phase unwrap directly across -180 deg boundary
    angles_deg = np.array([0.0, -60.0, -135.0, -195.0, -250.0])
    phasors = np.exp(1j * np.radians(angles_deg))
    unwrapped = unwrap_phase_deg(phasors)
    assert np.allclose(unwrapped, angles_deg, atol=1e-9)
    # Inverting measured signal (-phasors) recovers exact return ratio
    assert np.allclose(return_ratio_from_measured(-phasors), phasors, atol=1e-12)

    for preset_name in ("kuijk", "banba", "brokaw"):
        cfg = get_preset(preset_name)
        res = simulate_stability(cfg)
        assert res["sign_convention"] == "return_ratio_neg_vret_over_vinj"
        assert res["is_stable"] is True
        assert res["phase_deg"][0] == pytest.approx(0.0, abs=1.0)
        assert res["phase_deg"][-1] < -180.0
        assert 40.0 < res["phase_margin_deg"] < 80.0
        assert 10.0 < res["gain_margin_db"] < 35.0
        assert res["f_180_hz"] > res["ugf_hz"] > cfg.loop_p1_hz


def test_mismatch_monte_carlo_and_trim_gates() -> None:
    """Monte Carlo mismatch trims Banba well inside sigma <= 1 mV and +/-3 mV gates."""
    banba = banba_0v6_preset()
    res = simulate_mismatch(banba)
    assert res["n_samples"] == 32
    assert res["seed"] == TRIM_QUAL_SPEC["seed"]
    assert res["sigma_untrimmed_mv"] > 3.0
    assert res["sigma_trimmed_mv"] < 0.3
    assert res["sigma_reduction_ratio"] > 20.0
    assert res["passes_sigma_gate"] is True
    assert res["passes_window_gate"] is True
    assert res["within_3mv_trimmed"] == 32


@pytest.mark.parametrize("preset_name", ["kuijk", "banba", "brokaw"])
def test_bridge_vref_tc1_tc6_fit_and_json_export(tmp_path: Path, preset_name: str) -> None:
    """bridge_vref fits Tsividis curvature to TC1-TC6 within < 1 uV and writes valid JSON."""
    cfg = get_preset(preset_name)
    out_json = tmp_path / f"vref_{preset_name}.json"
    bridge = export_vref_json(cfg, out_json, poly_order=6)

    assert bridge.fit_order == 6
    assert len(bridge.tc_coeffs_v) == 6
    assert len(bridge.tc_poly_v) == 4
    assert bridge.max_fit_error_v < 1.0e-6

    # Check exported polynomial against physical dc_vref across full temperature range
    temps = np.linspace(cfg.sweep.temp_start_c, cfg.sweep.temp_stop_c, 51)
    v_phys = np.array([dc_vref(cfg, temp_c=float(t)) for t in temps])
    v_fit = evaluate_vref_poly(bridge, temps)
    assert np.max(np.abs(v_phys - v_fit)) < 1.0e-6

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == "bgr_model.bridge_vref.v1"
    assert payload["vref_config"]["v_nom_v"] == pytest.approx(dc_vref(cfg), rel=1e-12)
    assert len(payload["vref_config"]["tc_poly_v"]) == 4

    # Live cosim verification against datasheet-lab vref_model when available
    if DEFAULT_VREF_MODEL_SRC.is_dir():
        vref_cfg = to_vref_config(cfg, poly_order=6)
        from vref_model.core import dc_vout

        v_cosim = np.array([dc_vout(vref_cfg, temp_c=float(t)) for t in temps])
        assert np.max(np.abs(v_phys - v_cosim)) < 1.0e-6
        assert fit_bgr_to_vref_dict(cfg).v_nom_v == pytest.approx(vref_cfg.v_nom_v, rel=1e-12)


@pytest.mark.parametrize("preset_name", ["kuijk", "banba", "brokaw"])
def test_por_deadlock_escape_python_and_stuck_por_hold(preset_name: str) -> None:
    """POR holds 0 V with <= 100 pA leakage, escapes on release, and recovers after brownout."""
    cfg = get_preset(preset_name)
    # 1. Held in POR or EN=0 stays strictly at Vinit with leakage <= 100 pA
    assert dc_vref(cfg, por_high=True) == pytest.approx(cfg.v_init_v, abs=1e-12)
    assert dc_vref(cfg, enabled=False) == pytest.approx(cfg.v_init_v, abs=1e-12)
    iq_por = quiescent_current_a(cfg, por_high=True)
    assert 0.0 < iq_por <= 100.0e-12

    # 2. Full POR release + brownout reset + second POR escape sequence
    esc = simulate_por_deadlock_escape(cfg)
    assert esc["held_in_por"] is True
    assert esc["escaped_first"] is True
    assert esc["collapsed_in_brownout"] is True
    assert esc["escaped_after_brownout"] is True
    assert esc["leakage_ok"] is True
    assert esc["iq_off_a"] == pytest.approx(cfg.iq_off_a, rel=1e-6)
    assert esc["passed"] is True


def test_por_deadlock_leakage_uses_waveform_not_config() -> None:
    """POR leakage gate must sample simulated idd_a waveform rather than cfg.iq_off_a."""
    cfg = kuijk_1v25_preset()
    base = simulate_por_deadlock_escape(cfg)
    t = base["time_s"]
    v = base["vref_v"]

    # Inject 250 pA pre-POR leak while cfg.iq_off_a remains 50 pA -> must FAIL
    leaky_idd = base["idd_a"].copy()
    leaky_idd[t < cfg.sweep.por_release_s] = 250.0e-12
    res_leaky = build_deadlock_escape_result(
        cfg,
        t,
        v,
        leaky_idd,
        t_por_release_s=cfg.sweep.por_release_s,
        t_brownout_start_s=380.0e-6,
        t_brownout_end_s=520.0e-6,
        source="synthetic",
    )
    assert res_leaky["iq_off_a"] == pytest.approx(250.0e-12, rel=1e-9)
    assert res_leaky["leakage_ok"] is False
    assert res_leaky["passed"] is False

    # Inject strict 0 A pre-POR current -> must FAIL (non-physical zero current)
    zero_idd = base["idd_a"].copy()
    zero_idd[t < cfg.sweep.por_release_s] = 0.0
    res_zero = build_deadlock_escape_result(
        cfg,
        t,
        v,
        zero_idd,
        t_por_release_s=cfg.sweep.por_release_s,
        t_brownout_start_s=380.0e-6,
        t_brownout_end_s=520.0e-6,
        source="synthetic",
    )
    assert res_zero["leakage_ok"] is False
    assert res_zero["passed"] is False

    # Missing pre-POR window -> must FAIL with NaN iq_off_a
    res_no_pre = build_deadlock_escape_result(
        cfg,
        t,
        v,
        base["idd_a"],
        t_por_release_s=0.0,
        t_brownout_start_s=380.0e-6,
        t_brownout_end_s=520.0e-6,
        source="synthetic",
    )
    assert res_no_pre["held_in_por"] is False
    assert res_no_pre["leakage_ok"] is False
    assert math.isnan(res_no_pre["iq_off_a"])
    assert res_no_pre["passed"] is False


def test_ngspice_p1_benches_and_deadlock_escape_parity(tmp_path: Path) -> None:
    """Native ngspice trim, stability, mismatch, Brokaw, and POR deadlock escape match Python."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")

    # 1. Brokaw preset DC temp sweep parity
    brokaw = brokaw_1v22_preset()
    from bgr_model.ngspice_engine import simulate_temp_sweep_ngspice

    py_bt = simulate_temp_sweep(brokaw)
    ng_bt = simulate_temp_sweep_ngspice(brokaw, tmp_path / "brokaw")
    assert within_relative_tol(py_bt["vref_at_t0_v"], ng_bt["vref_at_t0_v"], rtol=0.02)
    assert within_relative_tol(py_bt["tc_box_ppm_per_k"], ng_bt["tc_box_ppm_per_k"], rtol=0.02)

    # 2. Trim parity (including non-zero bowing)
    banba_bow = replace(banba_0v6_preset(), trim_bow_frac=5.0e-4)
    py_tr = simulate_trim_sweep(banba_bow)
    ng_tr = simulate_trim_sweep_ngspice(banba_bow, tmp_path / "trim")
    assert within_relative_tol(py_tr["vref_center_v"], ng_tr["vref_center_v"], rtol=0.02)
    assert within_relative_tol(py_tr["trim_span_v"], ng_tr["trim_span_v"], rtol=0.02)
    assert within_relative_tol(py_tr["inl_max_lsb"], ng_tr["inl_max_lsb"], rtol=0.02)

    # 3. Stability parity (loop gain, UGF, PM, GM)
    kuijk = kuijk_1v25_preset()
    py_st = simulate_stability(kuijk)
    ng_st = simulate_stability_ngspice(kuijk, tmp_path / "stability")
    assert within_relative_tol(py_st["loop_gain_dc_db"], ng_st["loop_gain_dc_db"], rtol=0.02)
    assert within_relative_tol(py_st["ugf_hz"], ng_st["ugf_hz"], rtol=0.02)
    assert within_relative_tol(py_st["phase_margin_deg"], ng_st["phase_margin_deg"], rtol=0.02)
    assert within_relative_tol(py_st["gain_margin_db"], ng_st["gain_margin_db"], rtol=0.02)

    # 4. Mismatch Monte Carlo parity (untrimmed & trimmed sigma)
    banba = banba_0v6_preset()
    py_mc = simulate_mismatch(banba)
    ng_mc = simulate_mismatch_ngspice(banba, tmp_path / "mismatch")
    assert within_relative_tol(
        py_mc["sigma_untrimmed_mv"], ng_mc["sigma_untrimmed_mv"], rtol=0.02
    )
    assert within_relative_tol(py_mc["sigma_trimmed_mv"], ng_mc["sigma_trimmed_mv"], rtol=0.02)
    assert ng_mc["passes_sigma_gate"] is True
    assert ng_mc["passes_window_gate"] is True

    # 5. POR deadlock escape + brownout recovery in native ngspice (good & leaky)
    ng_esc = simulate_por_deadlock_escape_ngspice(brokaw, tmp_path / "deadlock")
    assert ng_esc["leakage_ok"] is True
    assert ng_esc["iq_off_a"] == pytest.approx(brokaw.iq_off_a, rel=1e-3)
    assert ng_esc["passed"] is True

    brokaw_leaky = replace(brokaw, iq_off_a=250.0e-12)
    ng_esc_leaky = simulate_por_deadlock_escape_ngspice(brokaw_leaky, tmp_path / "deadlock_leaky")
    assert ng_esc_leaky["iq_off_a"] == pytest.approx(250.0e-12, rel=1e-3)
    assert ng_esc_leaky["leakage_ok"] is False
    assert ng_esc_leaky["passed"] is False


def test_spectre_p1_deck_rendering() -> None:
    """Spectre decks render cleanly for trim, stability, mismatch, Brokaw, and deadlock escape."""
    brokaw = brokaw_1v22_preset()
    trim_deck = render_spectre_deck(brokaw, bench="trim_sweep")
    assert "PTAT_GAIN_MULT=2" in trim_deck
    assert "dc1 dc param=trim_code_sweep start=0 stop=127 step=1" in trim_deck

    stab_deck = render_spectre_deck(brokaw, bench="stability")
    assert "configurable_bgr_loop" in stab_deck
    assert "ac1 ac" in stab_deck

    from bgr_model.mismatch import generate_mismatch_draws

    draws = generate_mismatch_draws(brokaw, n_samples=4, seed=123)
    mc_deck = render_mismatch_spectre_deck(brokaw, draws, [64] * 4)
    assert "I_s3" in mc_deck
    assert "dc1 dc" in mc_deck

    dl_deck = render_deadlock_escape_spectre_deck(
        brokaw,
        t_por_release_s=20e-6,
        t_brownout_start_s=380e-6,
        t_brownout_end_s=520e-6,
        t_stop_s=900e-6,
    )
    assert "Vpor (por 0) vsource type=pwl" in dl_deck
    assert "save vref Vdd:p" in dl_deck
    assert "iabstol=1e-15" in dl_deck
