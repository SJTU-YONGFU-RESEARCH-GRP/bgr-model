"""Regression tests for R1 GPT review P2 items (#6, #8, #9, #10, #11)."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bgr_model import (
    BgrNoiseConfig,
    compare_engine_metrics,
    kuijk_1v25_preset,
    simulate_noise,
    simulate_stability,
)
from bgr_model.compare import within_relative_tol
from bgr_model.ngspice_engine import (
    render_stability_netlist,
    simulate_noise_ngspice,
    simulate_stability_ngspice,
)
from bgr_model.spectre_engine import (
    SpectreNotFoundError,
    find_spectre_executable,
    render_spectre_deck,
    simulate_noise_spectre,
    simulate_stability_spectre,
)


def _has_spectre() -> bool:
    try:
        find_spectre_executable()
        return True
    except SpectreNotFoundError:
        return False


def test_p2_6_spectre_lin_grid_uses_points_minus_one() -> None:
    """R1 P2 #6: Spectre DC sweeps use lin=points-1 to match Python/ngspice exact grid count."""
    cfg = kuijk_1v25_preset()
    do_deck = render_spectre_deck(cfg, bench="dropout_sweep")
    assert f"lin={cfg.sweep.vdd_dropout_points - 1}" in do_deck
    t_deck = render_spectre_deck(cfg, bench="temp_sweep")
    assert f"lin={cfg.sweep.temp_points - 1}" in t_deck


def test_p2_8_disabled_noise_preserves_real_sim_values(tmp_path: Path) -> None:
    """R1 P2 #8: disabled noise mode returns genuine zero simulator traces without post-hoc overwrite."""
    base = kuijk_1v25_preset()
    cfg_off = replace(base, noise=replace(base.noise, enable_noise=False))

    py_res = simulate_noise(cfg_off)
    assert np.all(py_res["en_v_per_sqrt_hz"] == 0.0)

    if shutil.which("ngspice") is not None:
        ng_res = simulate_noise_ngspice(cfg_off, tmp_path / "ng")
        assert np.all(np.isfinite(ng_res["en_v_per_sqrt_hz"]))
        assert float(np.max(np.abs(ng_res["en_v_per_sqrt_hz"]))) < 1.0e-18

    if _has_spectre():
        sp_res = simulate_noise_spectre(cfg_off, tmp_path / "sp")
        assert np.all(np.isfinite(sp_res["en_v_per_sqrt_hz"]))
        assert float(np.max(np.abs(sp_res["en_v_per_sqrt_hz"]))) < 1.0e-18


def test_p2_9_deembed_lp_pole_in_flicker_corner() -> None:
    """R1 P2 #9: de-embedding en_lp_pole_hz yields unbiased flicker_corner at 100 kHz and low LP poles."""
    base = kuijk_1v25_preset()
    # 100 kHz LP pole (previously misreported 7.07 MHz without roll-off handling)
    cfg_100k = replace(
        base,
        noise=BgrNoiseConfig(
            en_white_v_per_sqrt_hz=25.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=200.0e-9,
            en_flicker_ef=1.0,
            en_lp_pole_hz=100.0e3,
        ),
    )
    res_100k = simulate_noise(cfg_100k)
    assert res_100k["en_white_v_per_sqrt_hz"] == pytest.approx(25.0e-9, rel=1e-3)
    assert res_100k["flicker_corner_hz"] == pytest.approx(64.0, rel=0.02)

    # Low LP pole right near the flicker corner (100 Hz) must still de-embed accurately
    cfg_low_lp = replace(
        base,
        noise=BgrNoiseConfig(
            en_white_v_per_sqrt_hz=25.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=200.0e-9,
            en_flicker_ef=1.0,
            en_lp_pole_hz=100.0,
        ),
    )
    res_low = simulate_noise(cfg_low_lp)
    assert res_low["en_white_v_per_sqrt_hz"] == pytest.approx(25.0e-9, rel=1e-3)
    assert res_low["flicker_corner_hz"] == pytest.approx(64.0, rel=0.02)


def test_p2_10_infinite_gain_margin_comparison(tmp_path: Path) -> None:
    """R1 P2 #10: matching +inf gain_margin_db (no -180 deg crossing) passes; mismatch fails."""
    assert within_relative_tol(float("inf"), float("inf")) is True
    assert within_relative_tol(float("inf"), 20.0) is False
    assert within_relative_tol(20.0, float("inf")) is False
    assert within_relative_tol(float("nan"), float("nan")) is False

    # Two-pole loop (loop_p3_hz = 0) produces +inf gain_margin_db
    cfg_2p = replace(kuijk_1v25_preset(), loop_p3_hz=0.0)
    st = simulate_stability(cfg_2p)
    assert math.isinf(st["gain_margin_db"]) and st["gain_margin_db"] > 0.0

    for eng in ("python", "ngspice", "spectre"):
        d = tmp_path / "agree" / eng
        d.mkdir(parents=True)
        (d / "bgr_metrics.json").write_text(
            json.dumps({"stability": {"gain_margin_db": float("inf"), "phase_margin_deg": 60.0}}),
            encoding="utf-8",
        )
    res_ok = compare_engine_metrics(
        tmp_path / "agree",
        metric_keys=("stability.gain_margin_db", "stability.phase_margin_deg"),
        strict=True,
    )
    assert res_ok.passed is True
    assert not res_ok.missing_metrics

    # One finite vs one +inf must FAIL
    for eng, gm in (("python", float("inf")), ("ngspice", 18.5)):
        d = tmp_path / "mismatch" / eng
        d.mkdir(parents=True)
        (d / "bgr_metrics.json").write_text(
            json.dumps({"stability": {"gain_margin_db": gm}}),
            encoding="utf-8",
        )
    res_bad = compare_engine_metrics(
        tmp_path / "mismatch",
        engines=("python", "ngspice"),
        metric_keys=("stability.gain_margin_db",),
        strict=True,
    )
    assert res_bad.passed is False


def test_p2_11_ngspice_loop_zero_stage_is_buffered(tmp_path: Path) -> None:
    """R1 P2 #11: ngspice stability loop buffers R2/C2 when loop_z1_hz > 0 (no RC mutual loading)."""
    cfg = replace(kuijk_1v25_preset(), loop_z1_hz=1.5e6)
    net = render_stability_netlist(cfg, wrdata_name="stability.wrdata")
    assert "E2 n_s2_in 0 n_s1 0 1.0" in net

    py_st = simulate_stability(cfg)
    if shutil.which("ngspice") is not None:
        ng_st = simulate_stability_ngspice(cfg, tmp_path / "ng")
        assert abs(ng_st["phase_margin_deg"] - py_st["phase_margin_deg"]) < 0.05
        assert within_relative_tol(py_st["ugf_hz"], ng_st["ugf_hz"], rtol=1e-3)
        assert within_relative_tol(py_st["gain_margin_db"], ng_st["gain_margin_db"], rtol=1e-3)

    if _has_spectre():
        sp_st = simulate_stability_spectre(cfg, tmp_path / "sp")
        assert abs(sp_st["phase_margin_deg"] - py_st["phase_margin_deg"]) < 0.05
        assert within_relative_tol(py_st["ugf_hz"], sp_st["ugf_hz"], rtol=1e-3)
