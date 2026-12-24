"""Shared CLI helpers for bgr-model bench scripts."""

from __future__ import annotations

import argparse
from dataclasses import replace

from bgr_model.config import BgrConfig, BgrNoiseConfig, NoiseModelMode, get_preset


def add_bgr_args(parser: argparse.ArgumentParser) -> None:
    """Register bandgap physics, topology preset, and trim CLI flags."""
    parser.add_argument(
        "--preset",
        choices=("kuijk", "banba", "brokaw", "malcovati", "curvature"),
        default="kuijk",
        help=(
            "Topology preset: kuijk (~1.25 V), banba (~0.6 V), brokaw (~1.22 V), "
            "or malcovati (~1.0 V)."
        ),
    )
    parser.add_argument("--t0-c", type=float, default=None, help="Reference temperature (°C).")
    parser.add_argument("--vg0-v", type=float, default=None, help="Bandgap Vg0 (V).")
    parser.add_argument("--vbe0-v", type=float, default=None, help="VBE at T0 (V).")
    parser.add_argument("--eta", type=float, default=None, help="Tsividis curvature eta.")
    parser.add_argument("--alpha", type=float, default=None, help="Bias current exponent alpha.")
    parser.add_argument("--n-area-ratio", type=float, default=None, help="BJT area ratio N.")
    parser.add_argument("--r2-over-r1", type=float, default=None, help="Override M0 = R2/R1.")
    parser.add_argument("--r1-tc-ppm-per-k", type=float, default=None, help="R1 TC (ppm/K).")
    parser.add_argument("--r2-tc-ppm-per-k", type=float, default=None, help="R2 TC (ppm/K).")
    parser.add_argument("--r3-tc-ppm-per-k", type=float, default=None, help="R3out TC (ppm/K).")
    parser.add_argument("--r1-tc2-ppm-per-k2", type=float, default=None, help="R1 TC2 (ppm/K^2).")
    parser.add_argument("--r2-tc2-ppm-per-k2", type=float, default=None, help="R2 TC2 (ppm/K^2).")
    parser.add_argument("--r3-tc2-ppm-per-k2", type=float, default=None, help="R3 TC2 (ppm/K^2).")
    parser.add_argument(
        "--curv-comp-gain", type=float, default=None, help="2nd-order curvature comp gain K_curv."
    )
    parser.add_argument(
        "--beta-0", type=float, default=None, help="Parasitic BJT beta at T0 (0=inf)."
    )
    parser.add_argument(
        "--beta-xtb", type=float, default=None, help="BJT beta temperature exponent."
    )
    parser.add_argument(
        "--r-base-err-ohm", type=float, default=None, help="Base-current error resistance (Ohm)."
    )
    parser.add_argument(
        "--ibias-ptat-frac", type=float, default=None, help="IBIAS PTAT blend fraction in [0, 1]."
    )
    parser.add_argument("--vos-v", type=float, default=None, help="Op-amp offset Vos (V).")
    parser.add_argument("--out-scale", type=float, default=None, help="Output scale R3out/R2.")
    parser.add_argument("--trim-code", type=int, default=None, help="7-bit R3out trim (0..127).")
    parser.add_argument(
        "--trim-bow-frac", type=float, default=None, help="Quadratic R3out trim bowing fraction."
    )
    parser.add_argument("--vdd-nom-v", type=float, default=None, help="Nominal VDD (V).")
    parser.add_argument("--v-headroom-v", type=float, default=None, help="Dropout headroom (V).")
    parser.add_argument(
        "--v-dropout-smooth-v", type=float, default=None, help="Dropout smoothing sigma (V)."
    )
    parser.add_argument("--psrr-dc-db", type=float, default=None, help="DC PSRR (dB).")
    parser.add_argument("--line-pole-hz", type=float, default=None, help="PSRR pole (Hz).")
    parser.add_argument("--psrr-zero-hz", type=float, default=None, help="PSRR zero (Hz).")
    parser.add_argument("--psrr-order", type=int, default=None, help="PSRR order (1..3).")
    parser.add_argument("--r-out-ohm", type=float, default=None, help="Output resistance (Ohm).")
    parser.add_argument("--tau-start-s", type=float, default=None, help="Startup tau (s).")


def add_noise_args(parser: argparse.ArgumentParser) -> None:
    """Register noise configuration CLI flags."""
    parser.add_argument(
        "--ideal", action="store_true", help="Disable offset and noise impairments."
    )
    parser.add_argument(
        "--en-white-nv-per-sqrt-hz",
        type=float,
        default=None,
        help="White noise density (nV/sqrt(Hz)).",
    )
    parser.add_argument(
        "--en-flicker-1hz-nv-per-sqrt-hz",
        type=float,
        default=None,
        help="Flicker noise density at 1 Hz (nV/sqrt(Hz)).",
    )
    parser.add_argument("--en-flicker-ef", type=float, default=None, help="Flicker exponent EF.")
    parser.add_argument(
        "--noise-mode",
        choices=("behavioral", "physical"),
        default=None,
        help="Noise model mode: behavioral (default) or device-level physical.",
    )
    parser.add_argument(
        "--opamp-en-white-nv",
        type=float,
        default=None,
        help="Op-amp input-referred white noise density (nV/sqrt(Hz), physical mode).",
    )
    parser.add_argument(
        "--opamp-en-flicker-1hz-nv",
        type=float,
        default=None,
        help="Op-amp input-referred flicker noise density at 1 Hz (nV/sqrt(Hz), physical mode).",
    )
    parser.add_argument(
        "--r1-ohm",
        type=float,
        default=None,
        help="PTAT resistor R1 at T0 (Ohm, physical mode; auto-derived if omitted).",
    )
    parser.add_argument(
        "--bjt-rb-ohm",
        type=float,
        default=None,
        help="BJT base spreading resistance Rb (Ohm, physical mode).",
    )
    parser.add_argument(
        "--mirror-en-white-nv",
        type=float,
        default=None,
        help="Current-mirror white noise density (nV/sqrt(Hz), physical mode).",
    )
    parser.add_argument(
        "--mirror-en-flicker-1hz-nv",
        type=float,
        default=None,
        help="Current-mirror flicker noise density at 1 Hz (nV/sqrt(Hz), physical mode).",
    )
    parser.add_argument(
        "--noise-loop-bw-hz",
        type=float,
        default=None,
        help="Effective 1st-order loop noise bandwidth (Hz, physical mode).",
    )
    parser.add_argument(
        "--en-lp-pole-hz",
        type=float,
        default=None,
        help="Optional output-stage noise low-pass pole (Hz; 0 disables).",
    )
    parser.add_argument(
        "--has-output-bjt",
        action="store_true",
        help="Enable 3-branch mirror-Q3 noise topology (NOISE_TOPO_MODE=2, physical mode).",
    )


def add_simulator_args(parser: argparse.ArgumentParser) -> None:
    """Register simulator selection flag."""
    parser.add_argument(
        "--simulator",
        choices=("python", "ngspice", "spectre"),
        default="python",
        help="Simulation engine (default: python).",
    )


def add_output_args(parser: argparse.ArgumentParser) -> None:
    """Register output directory flag."""
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/python",
        help="Directory for CSV/SVG/JSON/report artifacts.",
    )


def build_bgr_config(args: argparse.Namespace) -> BgrConfig:
    """Build a :class:`BgrConfig` starting from ``--preset`` with optional overrides."""
    base = get_preset(getattr(args, "preset", "kuijk"))
    ideal = bool(getattr(args, "ideal", False))
    updates: dict[str, object] = {}
    field_names = (
        "t0_c",
        "vg0_v",
        "vbe0_v",
        "eta",
        "alpha",
        "n_area_ratio",
        "r2_over_r1",
        "r1_tc_ppm_per_k",
        "r2_tc_ppm_per_k",
        "r3_tc_ppm_per_k",
        "r1_tc2_ppm_per_k2",
        "r2_tc2_ppm_per_k2",
        "r3_tc2_ppm_per_k2",
        "curv_comp_gain",
        "beta_0",
        "beta_xtb",
        "r_base_err_ohm",
        "ibias_ptat_frac",
        "vos_v",
        "out_scale",
        "trim_code",
        "trim_bow_frac",
        "vdd_nom_v",
        "v_headroom_v",
        "v_dropout_smooth_v",
        "psrr_dc_db",
        "line_pole_hz",
        "psrr_zero_hz",
        "psrr_order",
        "r_out_ohm",
        "tau_start_s",
    )
    for name in field_names:
        val = getattr(args, name, None)
        if val is not None:
            updates[name] = val

    noise = base.noise
    if ideal:
        updates["vos_v"] = 0.0
        noise = BgrNoiseConfig(
            en_white_v_per_sqrt_hz=0.0,
            en_flicker_1hz_v_per_sqrt_hz=0.0,
            en_flicker_ef=noise.en_flicker_ef,
            en_lp_pole_hz=noise.en_lp_pole_hz,
            enable_noise=False,
        )
    else:
        n_updates: dict[str, object] = {}
        en_w = getattr(args, "en_white_nv_per_sqrt_hz", None)
        if en_w is not None:
            n_updates["en_white_v_per_sqrt_hz"] = en_w * 1.0e-9
        en_f = getattr(args, "en_flicker_1hz_nv_per_sqrt_hz", None)
        if en_f is not None:
            n_updates["en_flicker_1hz_v_per_sqrt_hz"] = en_f * 1.0e-9
        ef = getattr(args, "en_flicker_ef", None)
        if ef is not None:
            n_updates["en_flicker_ef"] = ef
        en_lp_pole = getattr(args, "en_lp_pole_hz", None)
        if en_lp_pole is not None:
            n_updates["en_lp_pole_hz"] = en_lp_pole
        noise_mode = getattr(args, "noise_mode", None)
        if noise_mode is not None:
            n_updates["mode"] = NoiseModelMode(noise_mode)
        opamp_w = getattr(args, "opamp_en_white_nv", None)
        if opamp_w is not None:
            n_updates["opamp_en_white_v_per_sqrt_hz"] = opamp_w * 1.0e-9
        opamp_f = getattr(args, "opamp_en_flicker_1hz_nv", None)
        if opamp_f is not None:
            n_updates["opamp_en_flicker_1hz_v_per_sqrt_hz"] = opamp_f * 1.0e-9
        r1_ohm = getattr(args, "r1_ohm", None)
        if r1_ohm is not None:
            n_updates["r1_ohm"] = r1_ohm
        bjt_rb = getattr(args, "bjt_rb_ohm", None)
        if bjt_rb is not None:
            n_updates["bjt_rb_ohm"] = bjt_rb
        mirror_w = getattr(args, "mirror_en_white_nv", None)
        if mirror_w is not None:
            n_updates["mirror_en_white_v_per_sqrt_hz"] = mirror_w * 1.0e-9
        mirror_f = getattr(args, "mirror_en_flicker_1hz_nv", None)
        if mirror_f is not None:
            n_updates["mirror_en_flicker_1hz_v_per_sqrt_hz"] = mirror_f * 1.0e-9
        loop_bw = getattr(args, "noise_loop_bw_hz", None)
        if loop_bw is not None:
            n_updates["loop_bw_hz"] = loop_bw
        if getattr(args, "has_output_bjt", False):
            n_updates["has_output_bjt"] = True
        if n_updates:
            noise = replace(noise, **n_updates)

    updates["noise"] = noise
    return replace(base, **updates)


def resolve_engine_label(simulator: str) -> str:
    """Return a human-readable simulation engine label."""
    return {
        "python": "Python macromodel",
        "ngspice": "ngspice (native behavioral SPICE)",
        "spectre": "Cadence Spectre (Verilog-A)",
    }.get(simulator, simulator)
