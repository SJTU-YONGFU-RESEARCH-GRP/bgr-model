"""Tests for physical noise CLI flags, reports, metrics, and VrefConfig bridge."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from bgr_model.bridge_vref import fit_bgr_to_vref_dict
from bgr_model.cli_helpers import add_bgr_args, add_noise_args, build_bgr_config
from bgr_model.config import NoiseModelMode, kuijk_1v25_preset, with_physical_noise
from bgr_model.metrics import noise_metrics
from bgr_model.noise import resolve_physical_noise, simulate_noise

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _parse_cfg(argv: list[str]):
    parser = argparse.ArgumentParser()
    add_bgr_args(parser)
    add_noise_args(parser)
    args = parser.parse_args(argv)
    return build_bgr_config(args)


def test_cli_physical_noise_flags_wire_into_config() -> None:
    """All physical noise CLI flags parse and scale into BgrNoiseConfig."""
    cfg = _parse_cfg(
        [
            "--preset",
            "kuijk",
            "--noise-mode",
            "physical",
            "--opamp-en-white-nv",
            "15.5",
            "--opamp-en-flicker-1hz-nv",
            "140",
            "--r1-ohm",
            "22000",
            "--bjt-rb-ohm",
            "175",
            "--mirror-en-white-nv",
            "6.0",
            "--mirror-en-flicker-1hz-nv",
            "45.0",
            "--noise-loop-bw-hz",
            "2.5e6",
            "--en-lp-pole-hz",
            "800e3",
            "--has-output-bjt",
        ]
    )
    assert cfg.noise.mode == NoiseModelMode.PHYSICAL
    assert cfg.noise.is_physical
    assert cfg.noise.has_output_bjt is True
    assert cfg.noise.opamp_en_white_v_per_sqrt_hz == pytest.approx(15.5e-9)
    assert cfg.noise.opamp_en_flicker_1hz_v_per_sqrt_hz == pytest.approx(140.0e-9)
    assert cfg.noise.r1_ohm == pytest.approx(22000.0)
    assert cfg.noise.bjt_rb_ohm == pytest.approx(175.0)
    assert cfg.noise.mirror_en_white_v_per_sqrt_hz == pytest.approx(6.0e-9)
    assert cfg.noise.mirror_en_flicker_1hz_v_per_sqrt_hz == pytest.approx(45.0e-9)
    assert cfg.noise.loop_bw_hz == pytest.approx(2.5e6)
    assert cfg.noise.en_lp_pole_hz == pytest.approx(800.0e3)


def test_cli_ideal_disables_noise_and_offset() -> None:
    """--ideal disables offset and noise even when physical flags are provided."""
    cfg = _parse_cfg(
        [
            "--preset",
            "kuijk",
            "--ideal",
            "--noise-mode",
            "physical",
            "--opamp-en-white-nv",
            "20",
            "--has-output-bjt",
        ]
    )
    assert cfg.vos_v == 0.0
    assert cfg.noise.enable_noise is False
    assert cfg.noise.enabled is False
    assert cfg.noise.en_white_v_per_sqrt_hz == 0.0
    assert cfg.noise.en_flicker_1hz_v_per_sqrt_hz == 0.0


def test_noise_metrics_behavioral_vs_physical() -> None:
    """Behavioral noise metrics stay unchanged; physical adds breakdown summary keys."""
    beh_cfg = kuijk_1v25_preset()
    beh_metrics = noise_metrics(simulate_noise(beh_cfg))
    assert set(beh_metrics.keys()) == {
        "en_1hz_v_per_sqrt_hz",
        "en_white_v_per_sqrt_hz",
        "flicker_corner_hz",
        "integrated_noise_v",
        "source",
    }

    phys_cfg = with_physical_noise(kuijk_1v25_preset(), r1_ohm=20.0e3, bjt_rb_ohm=120.0)
    phys_res = simulate_noise(phys_cfg)
    phys_metrics = noise_metrics(phys_res)
    assert phys_metrics["noise_mode"] == "physical"
    assert phys_metrics["loop_bw_hz"] == pytest.approx(phys_res["breakdown"]["loop_bw_hz"])
    assert phys_metrics["r1_ohm"] == pytest.approx(phys_res["breakdown"]["r1_ohm"])
    share_keys = (
        "share_opamp_pct",
        "share_r1_pct",
        "share_r_out_pct",
        "share_q1_q2_pct",
        "share_q3_pct",
        "share_mirror_pct",
    )
    assert all(k in phys_metrics for k in share_keys)
    assert sum(phys_metrics[k] for k in share_keys) == pytest.approx(100.0, abs=1e-9)


def test_run_noise_cli_physical_artifacts_and_temp(tmp_path: Path) -> None:
    """run_noise.py emits CSV, SVG, NOISE_REPORT.md, and physical metrics in bgr_metrics.json."""
    out_27 = tmp_path / "phys_27"
    out_125 = tmp_path / "phys_125"
    for out, temp_c in ((out_27, "27"), (out_125, "125")):
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "run_noise.py"),
                "--preset",
                "kuijk",
                "--noise-mode",
                "physical",
                "--r1-ohm",
                "20000",
                "--bjt-rb-ohm",
                "120",
                "--opamp-en-white-nv",
                "12",
                "--noise-temp-c",
                temp_c,
                "--simulator",
                "python",
                "--output-dir",
                str(out),
            ],
            cwd=ROOT,
            check=True,
        )
    assert (out_27 / "noise_spectrum.csv").is_file()
    svg = out_27 / "noise_spectrum.svg"
    assert svg.is_file()
    svg_text = svg.read_text(encoding="utf-8")
    assert "Op-Amp" in svg_text
    assert "Resistors" in svg_text
    assert (out_27 / "NOISE_REPORT.md").is_file()

    m27 = json.loads((out_27 / "bgr_metrics.json").read_text(encoding="utf-8"))["noise"]
    m125 = json.loads((out_125 / "bgr_metrics.json").read_text(encoding="utf-8"))["noise"]
    assert m27["noise_mode"] == "physical"
    assert "share_opamp_pct" in m27
    assert "share_r1_pct" in m27
    assert "share_q1_q2_pct" in m27
    assert "share_mirror_pct" in m27
    assert (
        m27["share_opamp_pct"]
        + m27["share_r1_pct"]
        + m27["share_r_out_pct"]
        + m27["share_q1_q2_pct"]
        + m27["share_q3_pct"]
        + m27["share_mirror_pct"]
    ) == pytest.approx(100.0, abs=1e-9)
    assert m125["en_white_v_per_sqrt_hz"] > m27["en_white_v_per_sqrt_hz"]


def test_bridge_vref_behavioral_and_physical_noise() -> None:
    """fit_bgr_to_vref_dict preserves behavioral noise and translates physical noise."""
    beh_cfg = kuijk_1v25_preset()
    beh_noise = fit_bgr_to_vref_dict(beh_cfg).vref_dict["noise"]
    assert beh_noise["en_white_v_per_sqrt_hz"] == pytest.approx(
        beh_cfg.noise.en_white_v_per_sqrt_hz
    )
    assert beh_noise["en_flicker_1hz_v_per_sqrt_hz"] == pytest.approx(
        beh_cfg.noise.en_flicker_1hz_v_per_sqrt_hz
    )
    assert beh_noise["en_lp_pole_hz"] == pytest.approx(beh_cfg.noise.en_lp_pole_hz)

    phys_auto_lp = with_physical_noise(
        kuijk_1v25_preset(),
        opamp_en_white_v_per_sqrt_hz=15.0e-9,
        opamp_en_flicker_1hz_v_per_sqrt_hz=130.0e-9,
        loop_bw_hz=2.0e6,
        en_lp_pole_hz=0.0,
    )
    bd = resolve_physical_noise(phys_auto_lp)
    phys_noise = fit_bgr_to_vref_dict(phys_auto_lp).vref_dict["noise"]
    assert phys_noise["en_white_v_per_sqrt_hz"] == pytest.approx(
        bd["en_midband_white_v_per_sqrt_hz"], rel=1e-12
    )
    assert phys_noise["en_flicker_1hz_v_per_sqrt_hz"] == pytest.approx(
        math.sqrt(bd["loop_flicker_1hz_psd"] + bd["direct_flicker_1hz_psd"]), rel=1e-12
    )
    assert phys_noise["en_lp_pole_hz"] == pytest.approx(bd["loop_bw_hz"], rel=1e-12)

    phys_explicit_lp = with_physical_noise(
        kuijk_1v25_preset(),
        loop_bw_hz=2.0e6,
        en_lp_pole_hz=600.0e3,
    )
    assert fit_bgr_to_vref_dict(phys_explicit_lp).vref_dict["noise"][
        "en_lp_pole_hz"
    ] == pytest.approx(600.0e3)
