"""Bridge physical BgrConfig to datasheet-lab VrefConfig (TC1-TC6 polynomial + JSON export)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig, get_preset
from bgr_model.core import dc_vref
from bgr_model.dropout import simulate_dropout
from bgr_model.io import package_root
from bgr_model.noise import resolve_physical_noise

MAX_VREF_TC_ORDER = 6


def discover_vref_model_src(vref_model_src: Path | None = None) -> Path:
    """Resolve sibling ``voltage-reference-model/src`` without hardcoded user paths."""
    if vref_model_src is not None:
        return Path(vref_model_src)
    env_src = os.environ.get("VREF_MODEL_SRC")
    if env_src:
        return Path(env_src)
    repo = package_root()
    candidates = (
        repo.parent / "voltage-reference-model" / "src",
        repo.parent / "datasheet-lab" / "models" / "voltage-reference-model" / "src",
        repo.parent.parent / "models" / "voltage-reference-model" / "src",
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


DEFAULT_VREF_MODEL_SRC = discover_vref_model_src()


@dataclass(frozen=True)
class VrefBridgeResult:
    """Fitted TC1-TC6 polynomial and ``VrefConfig``-compatible payload."""

    topology: str
    v_nom_v: float
    t0_c: float
    fit_order: int
    tc_coeffs_v: tuple[float, ...]
    tc1_ppm_per_c: float
    tc2_v_per_c2: float
    tc_poly_v: tuple[float, ...]
    max_fit_error_v: float
    rms_fit_error_v: float
    vref_dict: dict[str, Any]


def fit_tsividis_tc_polynomial(
    cfg: BgrConfig,
    *,
    poly_order: int = MAX_VREF_TC_ORDER,
    temp_points: int = 201,
) -> tuple[float, tuple[float, ...], float, float]:
    """Fit zero-intercept polynomial ``dV(dT) = sum_{k=1..p} c_k * (T - T0)^k``.

    Solving on scaled coordinates ``u = (T - T0) / S`` keeps the Vandermonde
    system well-conditioned through 6th order and guarantees exact agreement at
    ``T = T0`` (``dV(0) = 0``).
    """
    order = int(poly_order)
    if not 1 <= order <= MAX_VREF_TC_ORDER:
        raise ValueError(f"poly_order must be in [1, {MAX_VREF_TC_ORDER}], got {order}")
    n_pts = max(int(temp_points), order + 2)

    temp_c = np.linspace(cfg.sweep.temp_start_c, cfg.sweep.temp_stop_c, n_pts, dtype=np.float64)
    v_phys = np.array([dc_vref(cfg, temp_c=float(t)) for t in temp_c], dtype=np.float64)
    v0 = dc_vref(cfg, temp_c=cfg.t0_c)

    dt = temp_c - cfg.t0_c
    y = v_phys - v0
    scale = max(float(np.max(np.abs(dt))), 1.0)
    u = dt / scale

    # Zero-intercept Vandermonde matrix: columns [u^1, u^2, ..., u^order]
    vand = np.column_stack([u**k for k in range(1, order + 1)])
    scaled_coeffs, *_ = np.linalg.lstsq(vand, y, rcond=None)
    coeffs_v = tuple(
        float(scaled_coeffs[idx] / (scale ** (idx + 1))) for idx in range(order)
    )

    y_hat = np.zeros_like(dt)
    dt_pow = np.ones_like(dt)
    for c_k in coeffs_v:
        dt_pow = dt_pow * dt
        y_hat = y_hat + c_k * dt_pow
    residual = y - y_hat
    max_err = float(np.max(np.abs(residual)))
    rms_err = float(np.sqrt(np.mean(residual**2)))
    return float(v0), coeffs_v, max_err, rms_err


def evaluate_vref_poly(
    bridge: VrefBridgeResult,
    temp_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate exported ``VrefConfig`` TC1-TC6 temperature curve without external imports."""
    t = np.asarray(temp_c, dtype=np.float64)
    dt = t - bridge.t0_c
    v = np.full_like(dt, bridge.v_nom_v, dtype=np.float64)
    dt_pow = np.ones_like(dt, dtype=np.float64)
    for c_k in bridge.tc_coeffs_v:
        dt_pow = dt_pow * dt
        v = v + c_k * dt_pow
    return v


def fit_bgr_to_vref_dict(
    cfg: BgrConfig,
    *,
    poly_order: int = MAX_VREF_TC_ORDER,
    temp_points: int = 201,
) -> VrefBridgeResult:
    """Fit a physical ``BgrConfig`` and return a ``VrefConfig``-compatible dictionary."""
    v_nom_v, coeffs_v, max_err_v, rms_err_v = fit_tsividis_tc_polynomial(
        cfg, poly_order=poly_order, temp_points=temp_points
    )
    tc1_v_per_c = coeffs_v[0]
    tc1_ppm_per_c = (tc1_v_per_c / v_nom_v) * 1.0e6
    tc2_v_per_c2 = coeffs_v[1] if len(coeffs_v) >= 2 else 0.0
    tc_poly_v = tuple(coeffs_v[2:]) if len(coeffs_v) > 2 else ()

    dropout_res = simulate_dropout(cfg)
    vdd_min_v = float(dropout_res["vdd_dropout_v"])
    vdd_dropout_start_scale = max(cfg.sweep.vdd_dropout_start_v / cfg.vdd_nom_v, 0.05)

    noise_en_white = float(cfg.noise.en_white_v_per_sqrt_hz)
    noise_en_flicker_1hz = float(cfg.noise.en_flicker_1hz_v_per_sqrt_hz)
    noise_en_lp_pole_hz = float(cfg.noise.en_lp_pole_hz)
    if cfg.noise.is_physical:
        bd = resolve_physical_noise(cfg)
        noise_en_white = float(bd["en_midband_white_v_per_sqrt_hz"])
        noise_en_flicker_1hz = float(
            math.sqrt(max(bd["loop_flicker_1hz_psd"] + bd["direct_flicker_1hz_psd"], 0.0))
        )
        noise_en_lp_pole_hz = float(
            cfg.noise.en_lp_pole_hz if cfg.noise.en_lp_pole_hz > 0.0 else bd["loop_bw_hz"]
        )

    vref_dict: dict[str, Any] = {
        "v_nom_v": v_nom_v,
        "vdd_nom_v": float(cfg.vdd_nom_v),
        "vss_v": float(cfg.vss_v),
        "t0_c": float(cfg.t0_c),
        "offset_frac": 0.0,
        "tc1_ppm_per_c": float(tc1_ppm_per_c),
        "tc2_v_per_c2": float(tc2_v_per_c2),
        "tc_poly_v": list(tc_poly_v),
        "line_reg_v_per_v": float(cfg.effective_line_reg_v_per_v),
        "line_reg2_v_per_v2": 0.0,
        "line_reg_poly_v": [],
        "load_reg_v_per_a": float(cfg.r_out_ohm),
        "load_reg2_v_per_a2": 0.0,
        "load_reg_poly_v": [],
        "psrr_dc_db": float(cfg.psrr_dc_db),
        "line_pole_hz": float(cfg.line_pole_hz),
        "psrr_zero_hz": float(cfg.psrr_zero_hz),
        "psrr_order": int(cfg.psrr_order),
        "iq_a": float(cfg.iq_a),
        "iq_tc_a_per_c": float(cfg.iq_tc_a_per_c),
        "r_out_ohm": float(cfg.r_out_ohm),
        "load_pole_hz": float(cfg.load_pole_hz),
        "vdd_min_v": vdd_min_v,
        "v_headroom_v": float(cfg.v_headroom_v),
        "tau_start_s": float(cfg.tau_start_s),
        "v_init_v": float(cfg.v_init_v),
        "rail_mode": "single",
        "rail_mismatch_frac": 0.0,
        "sweep": {
            "temp_start_c": float(cfg.sweep.temp_start_c),
            "temp_stop_c": float(cfg.sweep.temp_stop_c),
            "temp_points": int(cfg.sweep.temp_points),
            "vdd_scale_start": float(cfg.sweep.vdd_scale_start),
            "vdd_scale_stop": float(cfg.sweep.vdd_scale_stop),
            "vdd_points": int(cfg.sweep.vdd_points),
            "vdd_dropout_start_scale": float(vdd_dropout_start_scale),
            "vdd_dropout_stop_scale": float(cfg.sweep.vdd_dropout_stop_scale),
            "vdd_dropout_points": int(cfg.sweep.vdd_dropout_points),
            "i_load_max_a": float(cfg.sweep.i_load_max_a),
            "i_load_points": int(cfg.sweep.i_load_points),
            "f_start_hz": float(cfg.sweep.f_start_hz),
            "f_stop_hz": float(cfg.sweep.f_stop_hz),
            "points_per_decade": int(cfg.sweep.points_per_decade),
            "startup_duration_s": float(cfg.sweep.startup_duration_s),
            "startup_points": int(cfg.sweep.startup_points),
            "settle_epsilon_frac": float(cfg.sweep.settle_epsilon_frac),
        },
        "noise": {
            "en_white_v_per_sqrt_hz": noise_en_white,
            "en_flicker_1hz_v_per_sqrt_hz": noise_en_flicker_1hz,
            "en_flicker_ef": float(cfg.noise.en_flicker_ef),
            "en_peak_gain": 0.0,
            "en_peak_f0_hz": 10.0e3,
            "en_peak_q": 1.5,
            "en_lp_pole_hz": noise_en_lp_pole_hz,
            "enable_noise": bool(cfg.noise.enable_noise),
            "noise_seed": 1,
        },
    }

    return VrefBridgeResult(
        topology=cfg.topology.value,
        v_nom_v=v_nom_v,
        t0_c=float(cfg.t0_c),
        fit_order=int(poly_order),
        tc_coeffs_v=coeffs_v,
        tc1_ppm_per_c=float(tc1_ppm_per_c),
        tc2_v_per_c2=float(tc2_v_per_c2),
        tc_poly_v=tc_poly_v,
        max_fit_error_v=max_err_v,
        rms_fit_error_v=rms_err_v,
        vref_dict=vref_dict,
    )


def export_vref_json(
    cfg: BgrConfig,
    path: Path,
    *,
    poly_order: int = MAX_VREF_TC_ORDER,
    temp_points: int = 201,
) -> VrefBridgeResult:
    """Fit ``cfg`` and write a ``VrefConfig``-compatible JSON export for cosim."""
    bridge = fit_bgr_to_vref_dict(cfg, poly_order=poly_order, temp_points=temp_points)
    payload = {
        "schema": "bgr_model.bridge_vref.v1",
        "source_topology": bridge.topology,
        "fit_order": bridge.fit_order,
        "fit_metrics": {
            "max_fit_error_v": bridge.max_fit_error_v,
            "rms_fit_error_v": bridge.rms_fit_error_v,
            "tc_coeffs_v": list(bridge.tc_coeffs_v),
        },
        "vref_config": bridge.vref_dict,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return bridge


def to_vref_config(
    cfg: BgrConfig,
    *,
    poly_order: int = MAX_VREF_TC_ORDER,
    temp_points: int = 201,
    vref_model_src: Path | None = None,
) -> Any:
    """Construct a live ``vref_model.config.VrefConfig`` instance from ``BgrConfig``.

    Automatically imports ``vref_model`` if installed on ``sys.path`` or present at
    ``vref_model_src`` (defaulting to the sibling ``datasheet-lab`` checkout).
    """
    try:
        from vref_model.config import BenchSweepConfig, RailMode, VrefConfig, VrefNoiseConfig
    except ImportError:
        candidate = discover_vref_model_src(vref_model_src)
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        from vref_model.config import BenchSweepConfig, RailMode, VrefConfig, VrefNoiseConfig

    bridge = fit_bgr_to_vref_dict(cfg, poly_order=poly_order, temp_points=temp_points)
    raw = dict(bridge.vref_dict)
    sweep_cfg = BenchSweepConfig(**raw.pop("sweep"))
    noise_cfg = VrefNoiseConfig(**raw.pop("noise"))
    rail_mode = RailMode(raw.pop("rail_mode"))
    raw["tc_poly_v"] = tuple(raw["tc_poly_v"])
    raw["line_reg_poly_v"] = tuple(raw["line_reg_poly_v"])
    raw["load_reg_poly_v"] = tuple(raw["load_reg_poly_v"])
    return VrefConfig(
        **raw,
        rail_mode=rail_mode,
        sweep=sweep_cfg,
        noise=noise_cfg,
    )


def main() -> int:
    """CLI entry point for exporting a physical BGR preset to VrefConfig JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=("kuijk", "banba", "brokaw"),
        default="kuijk",
        help="Physical BGR topology preset to export.",
    )
    parser.add_argument(
        "--poly-order",
        type=int,
        default=MAX_VREF_TC_ORDER,
        help="TC polynomial fit order (1..6, default: 6).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON file path.",
    )
    args = parser.parse_args()
    cfg = get_preset(args.preset)
    bridge = export_vref_json(cfg, args.output, poly_order=args.poly_order)
    print(
        f"Exported {bridge.topology} -> {args.output} "
        f"(Vnom={bridge.v_nom_v:.6f} V, order={bridge.fit_order}, "
        f"max_err={bridge.max_fit_error_v:.3e} V)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
