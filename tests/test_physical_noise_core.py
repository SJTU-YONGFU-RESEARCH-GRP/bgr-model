"""Unit tests for Stage 0 two-path physical BGR noise model contract and analytical accuracy."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bgr_model import (
    BOLTZMANN_K,
    ELECTRON_Q,
    K_OVER_Q,
    BgrNoiseConfig,
    NoiseModelMode,
    banba_0v6_preset,
    brokaw_1v22_preset,
    flicker_corner_hz,
    kuijk_1v25_preset,
    malcovati_1v0_preset,
    noise_topology_mode,
    output_noise_density,
    physical_noise_spectrum_components,
    plot_noise_spectrum,
    resolve_noise_loop_bw_hz,
    resolve_physical_noise,
    resolve_r1_t0_ohm,
    simulate_noise,
    with_physical_noise,
)


def test_behavioral_presets_unchanged_by_default() -> None:
    """Default presets remain in behavioral mode with exact legacy metrics."""
    for preset_fn, exp_white, exp_fc in (
        (kuijk_1v25_preset, 25.0e-9, 64.0),
        (banba_0v6_preset, 20.0e-9, 56.25),
        (brokaw_1v22_preset, 22.0e-9, 66.942),
    ):
        cfg = preset_fn()
        assert cfg.noise.mode == NoiseModelMode.BEHAVIORAL
        res = simulate_noise(cfg)
        assert res["breakdown"] is None
        assert res["en_white_v_per_sqrt_hz"] == pytest.approx(exp_white, rel=1e-4)
        assert res["flicker_corner_hz"] == pytest.approx(exp_fc, rel=0.02)


def test_three_article_closed_form_mirror_q3_exact_match() -> None:
    """Verify exact analytical match (<1e-12) to the 3-branch mirror-Q3 bandgap noise articles."""
    base = replace(
        kuijk_1v25_preset(),
        r1_tc_ppm_per_k=0.0,
        r2_tc_ppm_per_k=0.0,
        r3_tc_ppm_per_k=0.0,
        beta_0=100.0,
        r_base_err_ohm=0.0,
        vos_v=0.0,
        out_scale=1.0,
        trim_code=64,
    )
    cfg = with_physical_noise(
        base,
        opamp_en_white_v_per_sqrt_hz=15.0e-9,
        opamp_en_flicker_1hz_v_per_sqrt_hz=120.0e-9,
        r1_ohm=20.0e3,
        bjt_rb_ohm=150.0,
        mirror_en_white_v_per_sqrt_hz=0.0,
        mirror_en_flicker_1hz_v_per_sqrt_hz=0.0,
        loop_bw_hz=2.0e6,
        has_output_bjt=True,
    )
    assert noise_topology_mode(cfg) == 2

    bd = resolve_physical_noise(cfg)
    t_k = cfg.t0_k
    four_kt = 4.0 * BOLTZMANN_K * t_k
    m_eff = cfg.effective_ptat_gain  # (R2/R1) * alpha_F
    r1 = 20.0e3
    r2 = r1 * cfg.effective_r2_over_r1
    i_c = cfg.i_branch_a
    re = (K_OVER_Q * t_k) / i_c
    rb = 150.0
    i_b = i_c / cfg.beta_0

    # Article (1): Op-Amp noise gain = M_eff
    exp_op_w = (m_eff * 15.0e-9) ** 2
    exp_op_f = (m_eff * 120.0e-9) ** 2
    assert bd["opamp_white_psd"] == pytest.approx(exp_op_w, rel=1e-12, abs=0.0)
    assert bd["opamp_flicker_1hz_psd"] == pytest.approx(exp_op_f, rel=1e-12, abs=0.0)

    # Article (2): R1 amplified by M_eff^2 + R2 direct (gain 1)
    exp_r1 = (m_eff**2) * four_kt * r1
    exp_r2 = four_kt * r2
    assert bd["r1_psd"] == pytest.approx(exp_r1, rel=1e-12, abs=0.0)
    assert bd["r_out_psd"] == pytest.approx(exp_r2, rel=1e-12, abs=0.0)

    # Article (3): Q1/Q2 shot + rb + ib_shot amplified by M_eff^2; Q3 direct
    s_bjt = 2.0 * BOLTZMANN_K * t_k * re + four_kt * rb + 2.0 * ELECTRON_Q * i_b * rb * rb
    assert bd["q1_q2_psd"] == pytest.approx(2.0 * (m_eff**2) * s_bjt, rel=1e-12, abs=0.0)
    assert bd["q3_psd"] == pytest.approx(s_bjt, rel=1e-12, abs=0.0)

    # Frequency response: loop path rolls off at loop_bw_hz, direct path stays flat
    f_test = np.array([1.0e4, 2.0e6, 2.0e8])
    en = output_noise_density(f_test, cfg.noise, cfg=cfg)
    # At f = f_bw (2 MHz): loop PSD is halved, direct PSD unchanged
    psd_at_fbw = 0.5 * (bd["loop_white_psd"] + bd["loop_flicker_1hz_psd"] / 2.0e6) + bd[
        "direct_white_psd"
    ]
    assert en[1] == pytest.approx(math.sqrt(psd_at_fbw), rel=1e-12)
    # At f >> f_bw (200 MHz): approaches direct floor sqrt(direct_white_psd)
    assert en[2] == pytest.approx(math.sqrt(bd["direct_white_psd"]), rel=5e-3)


def test_topology_modes_and_share_sum() -> None:
    """All four presets resolve distinct topology modes and percentage shares summing to 100%."""
    for preset_fn, exp_mode in (
        (kuijk_1v25_preset, 0),
        (brokaw_1v22_preset, 0),
        (banba_0v6_preset, 1),
        (malcovati_1v0_preset, 1),
    ):
        cfg = with_physical_noise(preset_fn())
        assert noise_topology_mode(cfg) == exp_mode
        bd = resolve_physical_noise(cfg)
        assert sum(bd["shares_white_pct"].values()) == pytest.approx(100.0, abs=1e-9)
        assert bd["r1_t0_ohm"] == pytest.approx(resolve_r1_t0_ohm(cfg), rel=1e-12)
        assert bd["loop_bw_hz"] == pytest.approx(resolve_noise_loop_bw_hz(cfg), rel=1e-12)
        if exp_mode == 1:
            # Current-mode includes independent R3out direct thermal noise
            four_kt = 4.0 * BOLTZMANN_K * cfg.t0_k
            expected_rout = (bd["k_scale"] ** 2) * four_kt * bd["r2_ohm"] + four_kt * bd["r3_ohm"]
            assert bd["r_out_psd"] == pytest.approx(expected_rout, rel=1e-12, abs=0.0)


def test_physical_monotonicity_n_r1_temp_and_bandwidth() -> None:
    """Verify design rules: larger N, smaller R1, lower T, and narrower BW reduce noise."""
    base = with_physical_noise(kuijk_1v25_preset())

    # 1. Larger BJT area ratio N lowers R2/R1 -> lowers output white noise
    n8 = simulate_noise(replace(base, n_area_ratio=8.0))
    n24 = simulate_noise(replace(base, n_area_ratio=24.0))
    assert n24["en_white_v_per_sqrt_hz"] < n8["en_white_v_per_sqrt_hz"]

    # 2. Larger branch current (smaller auto-R1 and re) lowers resistor and BJT noise
    i3 = simulate_noise(replace(base, i_branch_a=3.0e-6))
    i12 = simulate_noise(replace(base, i_branch_a=12.0e-6))
    assert i12["en_white_v_per_sqrt_hz"] < i3["en_white_v_per_sqrt_hz"]

    # 3. Higher temperature increases thermal & shot white noise
    t27 = simulate_noise(base, temp_c=27.0)
    t125 = simulate_noise(base, temp_c=125.0)
    assert t125["en_white_v_per_sqrt_hz"] > t27["en_white_v_per_sqrt_hz"]

    # 4. Narrower loop bandwidth reduces integrated RMS noise
    bw_lo = simulate_noise(with_physical_noise(kuijk_1v25_preset(), loop_bw_hz=100.0e3))
    bw_hi = simulate_noise(with_physical_noise(kuijk_1v25_preset(), loop_bw_hz=5.0e6))
    assert bw_lo["integrated_noise_v"] < bw_hi["integrated_noise_v"]


def test_midband_white_floor_and_flicker_corner_extraction() -> None:
    """Midband white extraction accurately matches analytical floor despite HF roll-off."""
    cfg = with_physical_noise(
        kuijk_1v25_preset(),
        opamp_en_white_v_per_sqrt_hz=12.0e-9,
        opamp_en_flicker_1hz_v_per_sqrt_hz=150.0e-9,
        loop_bw_hz=1.5e6,
        en_lp_pole_hz=500.0e3,
    )
    res = simulate_noise(cfg)
    assert res["breakdown"] is not None
    assert res["en_white_v_per_sqrt_hz"] == pytest.approx(
        res["breakdown"]["en_midband_white_v_per_sqrt_hz"], rel=0.015
    )
    assert res["flicker_corner_hz"] == pytest.approx(
        flicker_corner_hz(cfg.noise, cfg=cfg), rel=0.03
    )


def test_components_and_plot_svg(tmp_path: Path) -> None:
    """Component PSD sum equals total PSD and SVG plot writes cleanly with overlays."""
    cfg = with_physical_noise(
        banba_0v6_preset(),
        mirror_en_white_v_per_sqrt_hz=8.0e-9,
        mirror_en_flicker_1hz_v_per_sqrt_hz=50.0e-9,
    )
    res = simulate_noise(cfg)
    comps = physical_noise_spectrum_components(res["frequency_hz"], cfg)
    summed = np.sqrt(
        comps["opamp"] ** 2 + comps["resistors"] ** 2 + comps["bjt"] ** 2 + comps["mirror"] ** 2
    )
    assert np.allclose(summed, comps["total"], rtol=1e-12)
    assert np.allclose(comps["total"], res["en_v_per_sqrt_hz"], rtol=1e-12)

    svg = plot_noise_spectrum(res, tmp_path / "physical_noise.svg", cfg=cfg)
    assert svg.is_file()
    assert svg.stat().st_size > 1000


def test_physical_noise_validation_guards() -> None:
    """Invalid physical noise settings raise ValueError."""
    with pytest.raises(ValueError):
        BgrNoiseConfig(mode=NoiseModelMode.PHYSICAL, r1_ohm=0.0)
    with pytest.raises(ValueError):
        BgrNoiseConfig(mode=NoiseModelMode.PHYSICAL, loop_bw_hz=-1.0)
    with pytest.raises(ValueError):
        BgrNoiseConfig(mode=NoiseModelMode.PHYSICAL, bjt_rb_ohm=-5.0)
    with pytest.raises(ValueError):
        replace(with_physical_noise(kuijk_1v25_preset()), i_branch_a=0.0)
    disabled = with_physical_noise(kuijk_1v25_preset(), enable_noise=False)
    res = simulate_noise(disabled)
    assert np.all(res["en_v_per_sqrt_hz"] == 0.0)


def test_r1_review_regressions_narrow_bw_and_explicit_noise_arg() -> None:
    """R1 #1/#3: narrow loop BW extracts true midband floor; explicit noise arg overrides cfg."""
    # R1 #1: narrow loop_bw_hz = 500 Hz must not pick the HF direct-path plateau (57.5 nV)
    narrow = with_physical_noise(kuijk_1v25_preset(), loop_bw_hz=500.0)
    res_n = simulate_noise(narrow)
    assert res_n["breakdown"] is not None
    assert res_n["en_white_v_per_sqrt_hz"] == pytest.approx(
        res_n["breakdown"]["en_midband_white_v_per_sqrt_hz"], rel=0.05
    )
    assert res_n["flicker_corner_hz"] == pytest.approx(
        flicker_corner_hz(narrow.noise, cfg=narrow), rel=0.05
    )

    # R1 #3: explicit noise passed to flicker_corner_hz / output_noise_density is honored
    base = with_physical_noise(kuijk_1v25_preset())
    no_flicker = replace(base.noise, opamp_en_flicker_1hz_v_per_sqrt_hz=0.0)
    assert flicker_corner_hz(no_flicker, cfg=base) == 0.0
    f_arr = np.array([1.0, 1.0e3])
    en_base = output_noise_density(f_arr, base.noise, cfg=base)
    en_no_flk = output_noise_density(f_arr, no_flicker, cfg=base)
    assert en_no_flk[0] < en_base[0] * 0.5
