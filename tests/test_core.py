"""Unit tests for BGR physical core equations, presets, trim, dropout, PSRR, noise, and startup."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from bgr_model import (
    K_OVER_Q,
    BgrConfig,
    BgrNoiseConfig,
    BgrTopology,
    banba_0v6_preset,
    core_vref_at_t,
    dc_line_sensitivity,
    dc_vref,
    dvbe_dt,
    flicker_corner_hz,
    get_preset,
    integrate_noise_rms,
    kuijk_1v25_preset,
    line_transfer,
    quiescent_current_a,
    ratio_at_t,
    simulate_dropout,
    simulate_line_reg,
    simulate_load_reg,
    simulate_noise,
    simulate_psrr,
    simulate_startup,
    simulate_temp_sweep,
    smooth_dropout,
    vbe_of_t,
    zero_tc_ratio,
)
from bgr_model.metrics import startup_metrics
from bgr_model.startup import build_startup_result


def test_tsividis_vbe_and_derivative_consistency() -> None:
    """Tsividis VBE(T) matches finite-difference dVBE/dT at T0."""
    cfg = kuijk_1v25_preset()
    t0 = cfg.t0_k
    assert vbe_of_t(t0, cfg) == pytest.approx(cfg.vbe0_v, rel=1e-12)
    eps = 1.0e-4
    fd = (vbe_of_t(t0 + eps, cfg) - vbe_of_t(t0 - eps, cfg)) / (2.0 * eps)
    assert dvbe_dt(t0, cfg) == pytest.approx(fd, rel=1e-9)


def test_zero_tc_ratio_cancels_first_order_slope_at_t0() -> None:
    """Auto zero-TC M0 cancels dV_bgr/dT at T0 including R3 TC and Vos derivatives."""
    for base in (kuijk_1v25_preset(), banba_0v6_preset(), get_preset("brokaw")):
        for cfg in (
            replace(base, vos_v=0.0, r3_tc_ppm_per_k=base.r2_tc_ppm_per_k),
            replace(
                base,
                vos_v=5.0e-3,
                r1_tc_ppm_per_k=20.0,
                r2_tc_ppm_per_k=25.0,
                r3_tc_ppm_per_k=450.0,
            ),
            replace(
                base,
                vos_v=-3.0e-3,
                r1_tc_ppm_per_k=-500.0,
                r2_tc_ppm_per_k=100.0,
                r3_tc_ppm_per_k=-250.0,
            ),
        ):
            m0 = zero_tc_ratio(cfg)
            assert m0 == pytest.approx(cfg.effective_r2_over_r1, rel=1e-12)
            t0 = cfg.t0_k
            eps = 1.0e-3
            slope = (core_vref_at_t(t0 + eps, cfg) - core_vref_at_t(t0 - eps, cfg)) / (2.0 * eps)
            assert abs(slope) < 1.0e-10


def test_kuijk_and_banba_presets() -> None:
    """Kuijk (~1.25 V) and Banba (~0.60 V) dual presets have physical outputs and TCs."""
    kuijk = get_preset("kuijk")
    banba = get_preset("banba")
    assert kuijk.topology == BgrTopology.KUIJK
    assert banba.topology == BgrTopology.BANBA
    assert dc_vref(kuijk) == pytest.approx(1.25, abs=0.01)
    assert dc_vref(banba) == pytest.approx(0.60, abs=0.01)

    t_k = simulate_temp_sweep(kuijk)
    t_b = simulate_temp_sweep(banba)
    assert 1.0 < t_k["tc_box_ppm_per_k"] < 30.0
    assert 1.0 < t_b["tc_box_ppm_per_k"] < 50.0


def test_opamp_offset_amplification_one_plus_m() -> None:
    """Systematic op-amp offset Vos is amplified by (1 + M) * out_scale at fixed R2/R1."""
    base = replace(kuijk_1v25_preset(), vos_v=0.0)
    m0 = base.effective_r2_over_r1
    shifted = replace(base, r2_over_r1=m0, vos_v=2.0e-3)
    dv = dc_vref(shifted) - dc_vref(base)
    assert dv == pytest.approx((1.0 + m0) * 2.0e-3, rel=1e-9)


def test_area_ratio_n_reduces_ratio_m_and_offset_gain() -> None:
    """Larger BJT area ratio N lowers zero-TC M0 and offset gain (1 + M0)."""
    c8 = replace(kuijk_1v25_preset(), n_area_ratio=8.0)
    c24 = replace(kuijk_1v25_preset(), n_area_ratio=24.0)
    assert c24.effective_r2_over_r1 < c8.effective_r2_over_r1
    assert ratio_at_t(c8.t0_k, c8) == pytest.approx(c8.effective_r2_over_r1, rel=1e-12)


def test_7bit_r3out_trim_monotonic_and_span() -> None:
    """7-bit R3out trim spans +/-5% around center code 64 monotonically."""
    base = banba_0v6_preset()
    assert base.trim_bits == 7
    assert base.trim_center_code == 64
    v0 = dc_vref(replace(base, trim_code=0))
    v64 = dc_vref(replace(base, trim_code=64))
    v127 = dc_vref(replace(base, trim_code=127))
    assert v0 < v64 < v127
    assert (v127 - v0) / v64 == pytest.approx(2.0 * base.trim_span_fraction, rel=1e-6)


def test_smooth_dropout_continuity_and_limits() -> None:
    """Smooth dropout matches Vdc at nominal VDD and tracks VDD - Vheadroom in dropout."""
    v_hi = smooth_dropout(1.25, 3.3, v_headroom_v=0.35, sigma_v=0.02)
    assert v_hi == pytest.approx(1.25, abs=1e-12)
    v_lo = smooth_dropout(1.25, 1.0, v_headroom_v=0.35, sigma_v=0.02)
    assert v_lo == pytest.approx(0.65, abs=1e-6)
    v_zero = smooth_dropout(1.25, 0.0, v_headroom_v=0.35, sigma_v=0.02)
    assert 0.0 <= v_zero < 1e-6


def test_psrr_biproper_no_dc_double_counting() -> None:
    """Biproper PSRR matches DC PSRR at 1 Hz and degrades cleanly above f_zero."""
    cfg = kuijk_1v25_preset()
    res = simulate_psrr(cfg)
    assert res["psrr_dc_db"] == pytest.approx(cfg.psrr_dc_db, abs=0.05)
    assert res["psrr_1khz_db"] < res["psrr_dc_db"]
    assert res["psrr_1mhz_db"] < res["psrr_1khz_db"]
    h_dc = line_transfer(cfg, np.array([1.0e-6]))
    assert abs(h_dc[0]) == pytest.approx(cfg.psrr_linear, rel=1e-6)


def test_psrr_degrades_in_dropout_region() -> None:
    """PSRR includes smooth-dropout limiter slope rather than reporting 60 dB at 1.6 V."""
    cfg = kuijk_1v25_preset()
    # At VDD = 1.6 V (dropout knee), limiter slope is ~0.48 V/V -> PSRR ~6.4 dB
    res_1v6 = simulate_psrr(cfg, vdd_v=1.6)
    expected_sens = dc_line_sensitivity(cfg, vdd_v=1.6)
    assert 0.35 < expected_sens < 0.65
    assert res_1v6["psrr_dc_db"] == pytest.approx(-20.0 * math.log10(expected_sens), abs=0.05)
    assert res_1v6["psrr_dc_db"] < 15.0

    # Same behavior when vdd_nom_v itself is biased in dropout
    cfg_low = replace(cfg, vdd_nom_v=1.6)
    res_cfg_low = simulate_psrr(cfg_low)
    assert res_cfg_low["psrr_dc_db"] < 15.0

    # Deep in dropout (VDD = 1.0 V): Vref tracks VDD - Vheadroom (PSRR ~0 dB across freq)
    res_1v0 = simulate_psrr(cfg, vdd_v=1.0)
    assert res_1v0["psrr_dc_db"] == pytest.approx(0.0, abs=0.05)
    assert res_1v0["psrr_1mhz_db"] == pytest.approx(0.0, abs=0.05)


def test_noise_trapezoid_and_flicker_corner() -> None:
    """Noise integration uses NumPy trapezoid cleanly and extracts accurate flicker corner."""
    cfg = kuijk_1v25_preset()
    res = simulate_noise(cfg)
    expected_fc = flicker_corner_hz(cfg.noise)
    assert res["flicker_corner_hz"] == pytest.approx(expected_fc, rel=0.02)
    assert res["integrated_noise_v"] > 0.0
    # Verify direct trapezoid integral on flat spectrum
    f = np.linspace(0.0, 100.0, 101)
    flat = np.full_like(f, 10.0e-9)
    assert integrate_noise_rms(f, flat) == pytest.approx(100.0e-9, rel=1e-9)


def test_por_startup_and_shutdown_leakage() -> None:
    """Startup holds output at Vinit during POR and settles exponentially after release."""
    cfg = kuijk_1v25_preset()
    res = simulate_startup(cfg)
    pre_por = res["vref_v"][res["time_s"] <= cfg.sweep.por_release_s]
    assert np.allclose(pre_por, cfg.v_init_v)
    expected_settle = -cfg.tau_start_s * math.log(cfg.sweep.settle_epsilon_frac)
    assert res["settled"] is True
    assert res["vref_target_v"] == pytest.approx(dc_vref(cfg), rel=1e-12)
    assert res["t_settle_s"] == pytest.approx(expected_settle, rel=1e-3)
    assert res["vref_final_v"] == pytest.approx(dc_vref(cfg), rel=1e-3)
    # Off-state leakage is finite <= 100 pA
    iq_off = quiescent_current_a(cfg, enabled=False)
    assert 0.0 < iq_off <= 100.0e-12


def test_startup_unconverged_and_stuck_at_zero_detected() -> None:
    """Startup uses independent dc_vref target and explicitly flags non-convergence."""
    cfg = kuijk_1v25_preset()
    # 1. Stuck at 0 V must NOT report instant convergence
    t = np.linspace(0.0, 500.0e-6, 501)
    stuck = build_startup_result(cfg, t, np.zeros_like(t), source="python")
    assert stuck["settled"] is False
    assert math.isnan(stuck["t_settle_s"])
    m_stuck = startup_metrics(stuck)
    assert m_stuck["settled"] is False
    assert m_stuck["t_settle_s"] is None

    # 2. Truncated window before 0.1% band must be flagged unconverged
    short_cfg = replace(
        cfg,
        sweep=replace(cfg.sweep, startup_duration_s=100.0e-6, startup_points=201),
    )
    short_res = simulate_startup(short_cfg)
    assert short_res["settled"] is False
    assert math.isnan(short_res["t_settle_s"])


def test_line_load_dropout_benches() -> None:
    """Line, load, and dropout benches produce physically signed metrics."""
    cfg = banba_0v6_preset()
    line = simulate_line_reg(cfg)
    load = simulate_load_reg(cfg)
    do = simulate_dropout(cfg)
    assert line["line_reg_v_per_v"] == pytest.approx(cfg.effective_line_reg_v_per_v, rel=1e-4)
    assert load["load_reg_v_per_a"] == pytest.approx(cfg.r_out_ohm, rel=1e-6)
    assert 1.0 < do["vdd_dropout_v"] < cfg.vdd_nom_v
    assert do["dropout_v"] == pytest.approx(cfg.v_headroom_v, abs=0.05)


def test_invalid_config_rejected() -> None:
    """Physically invalid inputs raise ValueError immediately."""
    with pytest.raises(ValueError):
        BgrConfig(n_area_ratio=1.0)
    with pytest.raises(ValueError):
        BgrConfig(trim_code=128)
    with pytest.raises(ValueError):
        BgrConfig(vg0_v=0.5, vbe0_v=0.7)
    assert K_OVER_Q == pytest.approx(8.617333262e-5, rel=1e-9)
    assert BgrNoiseConfig(enable_noise=False).enabled is False
