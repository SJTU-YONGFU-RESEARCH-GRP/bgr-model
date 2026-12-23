"""Core bandgap reference DC, quiescent-current, and small-signal transfer models."""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig
from bgr_model.physics import (
    alpha_f_at_t,
    beta_at_t,
    core_vref_at_t,
    dvbe_dt,
    i_bias_at_t,
    i_ctat_at_t,
    i_ptat_at_t,
    loop_gain_transfer,
    out_scale_at_t,
    ptat_gain_at_t,
    r1_factor_at_t,
    r2_factor_at_t,
    r3_factor_at_t,
    ratio_at_t,
    smooth_dropout,
    smooth_dropout_weights,
    trim_factor_for_code,
    v_curv_at_t,
    v_ib_err_at_t,
    vbe_of_t,
    zero_tc_ratio,
)

__all__ = [
    "IbiasSweepResult",
    "alpha_f_at_t",
    "beta_at_t",
    "build_ibias_sweep_result",
    "core_vref_at_t",
    "dc_ibias",
    "dc_line_sensitivity",
    "dc_vref",
    "dvbe_dt",
    "i_bias_at_t",
    "i_ctat_at_t",
    "i_ptat_at_t",
    "line_transfer",
    "log_frequency_sweep",
    "loop_gain_transfer",
    "out_scale_at_t",
    "ptat_gain_at_t",
    "quiescent_current_a",
    "r1_factor_at_t",
    "r2_factor_at_t",
    "r3_factor_at_t",
    "ratio_at_t",
    "simulate_ibias_sweep",
    "smooth_dropout",
    "trim_factor_for_code",
    "v_curv_at_t",
    "v_ib_err_at_t",
    "vbe_of_t",
    "z_out_transfer",
    "zero_tc_ratio",
]


class IbiasSweepResult(TypedDict):
    """Temperature sweep bundle for the 6-pin ``IBIAS`` branch current."""

    temp_c: NDArray[np.float64]
    ibias_a: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    ibias_at_t0_a: float
    ibias_min_a: float
    ibias_max_a: float
    ibias_tc_ppm_per_k: float
    source: str


def dc_vref(
    cfg: BgrConfig,
    *,
    vdd_v: float | None = None,
    iload_a: float = 0.0,
    temp_c: float | None = None,
    enabled: bool = True,
    por_high: bool = False,
) -> float:
    """Compute steady-state DC bandgap output voltage (V).

    Matches ``veriloga/configurable_bgr.va`` and ``testbench/ngspice/*.cir``.
    """
    vdd = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
    temp = cfg.t0_c if temp_c is None else float(temp_c)
    if not enabled or por_high:
        return cfg.v_init_v - cfg.r_out_ohm * iload_a

    t_k = temp + 273.15
    v_bgr = core_vref_at_t(t_k, cfg)
    delta_vdd = vdd - cfg.vdd_nom_v
    v_dc = v_bgr + cfg.effective_line_reg_v_per_v * delta_vdd
    v_limited = smooth_dropout(
        v_dc,
        vdd,
        v_headroom_v=cfg.v_headroom_v,
        sigma_v=cfg.v_dropout_smooth_v,
    )
    return float(v_limited - cfg.r_out_ohm * iload_a)


def dc_ibias(
    cfg: BgrConfig,
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
    enabled: bool = True,
    por_high: bool = False,
) -> float:
    """Compute steady-state DC bias branch output current :math:`I_{bias}` (A)."""
    temp = cfg.t0_c if temp_c is None else float(temp_c)
    t_k = temp + 273.15
    return float(
        i_bias_at_t(t_k, cfg, vdd_v=vdd_v, enabled=enabled, por_high=por_high)
    )


def build_ibias_sweep_result(
    cfg: BgrConfig,
    temp_c: NDArray[np.float64],
    ibias_a: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    source: str,
) -> IbiasSweepResult:
    """Assemble scalar ``IBIAS(T)`` sweep metrics from simulated arrays."""
    t = np.asarray(temp_c, dtype=np.float64)
    ib = np.asarray(ibias_a, dtype=np.float64)
    vr = np.asarray(vref_v, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    ib = ib[order]
    vr = vr[order]
    ib_t0 = float(np.interp(cfg.t0_c, t, ib))
    ib_min = float(np.min(ib))
    ib_max = float(np.max(ib))
    t_span = float(t[-1] - t[0])
    ib_mean = float(np.mean(ib))
    tc_ppm = (
        1.0e6 * (ib_max - ib_min) / (ib_mean * t_span)
        if (ib_mean > 0.0 and t_span > 0.0)
        else 0.0
    )
    return IbiasSweepResult(
        temp_c=t,
        ibias_a=ib,
        vref_v=vr,
        ibias_at_t0_a=ib_t0,
        ibias_min_a=ib_min,
        ibias_max_a=ib_max,
        ibias_tc_ppm_per_k=tc_ppm,
        source=source,
    )


def simulate_ibias_sweep(cfg: BgrConfig) -> IbiasSweepResult:
    """Simulate ``IBIAS(T)`` and ``Vref(T)`` over temperature in Python."""
    temp_c = np.linspace(
        cfg.sweep.temp_start_c,
        cfg.sweep.temp_stop_c,
        cfg.sweep.temp_points,
        dtype=np.float64,
    )
    ibias_a = np.array([dc_ibias(cfg, temp_c=float(t)) for t in temp_c], dtype=np.float64)
    vref_v = np.array([dc_vref(cfg, temp_c=float(t)) for t in temp_c], dtype=np.float64)
    return build_ibias_sweep_result(cfg, temp_c, ibias_a, vref_v, source="python")


def quiescent_current_a(
    cfg: BgrConfig,
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
    enabled: bool = True,
    por_high: bool = False,
) -> float:
    """Return quiescent supply current (A), retaining finite off-state leakage."""
    vdd = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
    temp = cfg.t0_c if temp_c is None else float(temp_c)
    rail_scale = min(1.0, max(0.0, vdd / max(cfg.vdd_nom_v * 0.5, 0.1)))
    if not enabled or por_high:
        return max(0.0, cfg.iq_off_a) * rail_scale
    dt = temp - cfg.t0_c
    return max(0.0, cfg.iq_a + cfg.iq_tc_a_per_c * dt) * rail_scale


def dc_line_sensitivity(
    cfg: BgrConfig,
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
    enabled: bool = True,
    por_high: bool = False,
) -> float:
    """Return exact DC supply sensitivity :math:`\\partial V_{ref}/\\partial V_{DD}` (V/V)."""
    if not enabled or por_high:
        return 0.0
    vdd = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
    temp = cfg.t0_c if temp_c is None else float(temp_c)
    t_k = temp + 273.15
    v_bgr = core_vref_at_t(t_k, cfg)
    k_line = cfg.effective_line_reg_v_per_v
    v_dc = v_bgr + k_line * (vdd - cfg.vdd_nom_v)
    w_dc, w_ceil, dvceil_dvdd = smooth_dropout_weights(
        v_dc,
        vdd,
        v_headroom_v=cfg.v_headroom_v,
        sigma_v=cfg.v_dropout_smooth_v,
    )
    return float(w_dc * k_line + w_ceil * dvceil_dvdd)


def line_transfer(
    cfg: BgrConfig,
    frequency_hz: NDArray[np.float64],
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
) -> NDArray[np.complex128]:
    """Supply-to-output small-signal transfer :math:`H_{line}(s)` (V/V).

    Uses the exact biproper AC-only formulation combined with the smooth-dropout
    operating-point slope shared with Verilog-A and ngspice:
    :math:`H(s) = w_{dc}[k_{line} + k_{psrr}(F(s) - 1)] + w_{ceil} dV_{ceil}/dV_{DD}`.
    In nominal operation (:math:`w_{dc} \\approx 1, w_{ceil} \\approx 0`), this reduces to
    :math:`k_{line} + k_{psrr}(F(s) - 1)`. In dropout, the limiter slope dominates so PSRR
    degrades physically toward 0 dB instead of reporting the nominal regulation floor.
    """
    vdd = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
    temp = cfg.t0_c if temp_c is None else float(temp_c)
    t_k = temp + 273.15
    v_bgr = core_vref_at_t(t_k, cfg)
    k_line = cfg.effective_line_reg_v_per_v
    v_dc = v_bgr + k_line * (vdd - cfg.vdd_nom_v)
    w_dc, w_ceil, dvceil_dvdd = smooth_dropout_weights(
        v_dc,
        vdd,
        v_headroom_v=cfg.v_headroom_v,
        sigma_v=cfg.v_dropout_smooth_v,
    )

    omega = 2.0 * np.pi * np.asarray(frequency_hz, dtype=np.float64)
    wp = 2.0 * np.pi * max(cfg.line_pole_hz, 1.0e-30)
    s = 1j * omega
    k_psrr = cfg.psrr_linear
    if cfg.psrr_zero_hz > 0.0:
        wz = 2.0 * np.pi * cfg.psrr_zero_hz
        order = max(1, min(int(cfg.psrr_order), 3))
        f_s = ((1.0 + s / wz) / (1.0 + s / wp)) ** order
    else:
        f_s = 1.0 / (1.0 + s / wp)
    h = w_dc * (k_line + k_psrr * (f_s - 1.0)) + w_ceil * dvceil_dvdd
    return h.astype(np.complex128)


def z_out_transfer(
    cfg: BgrConfig,
    frequency_hz: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Return output impedance transfer :math:`Z_{out}(s)` (Ohm)."""
    omega = 2.0 * np.pi * np.asarray(frequency_hz, dtype=np.float64)
    wp = 2.0 * np.pi * max(cfg.load_pole_hz, 1.0e-30)
    s = 1j * omega
    z = cfg.r_out_ohm / (1.0 + s / wp)
    return z.astype(np.complex128)


def log_frequency_sweep(
    f_start_hz: float,
    f_stop_hz: float,
    points_per_decade: int,
) -> NDArray[np.float64]:
    """Return a log-spaced frequency vector (Hz)."""
    if f_start_hz <= 0.0 or f_stop_hz <= f_start_hz:
        return np.array([f_start_hz], dtype=np.float64)
    decades = math.log10(f_stop_hz / f_start_hz)
    num = max(int(round(decades * points_per_decade)) + 1, 2)
    return np.logspace(math.log10(f_start_hz), math.log10(f_stop_hz), num=num, dtype=np.float64)
