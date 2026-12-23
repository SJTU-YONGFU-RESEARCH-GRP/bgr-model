"""Analytical bandgap physics: Tsividis VBE(T), Kuijk/Banba/Brokaw PTAT gain, loop & dropout."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from bgr_model.config import K_OVER_Q, BgrConfig, _solve_zero_tc_ratio


def vbe_of_t(t_k: float, cfg: BgrConfig) -> float:
    """Tsividis base-emitter voltage curvature equation :math:`V_{BE}(T)` (V)."""
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature t_k must be finite and positive")
    t0 = cfg.t0_k
    return (
        cfg.vg0_v
        - (cfg.vg0_v - cfg.vbe0_v) * (t_k / t0)
        - (cfg.eta - cfg.alpha) * K_OVER_Q * t_k * math.log(t_k / t0)
    )


def dvbe_dt(t_k: float, cfg: BgrConfig) -> float:
    """First derivative :math:`dV_{BE}/dT` (V/K) at temperature ``t_k``."""
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature t_k must be finite and positive")
    t0 = cfg.t0_k
    return -(cfg.vg0_v - cfg.vbe0_v) / t0 - (cfg.eta - cfg.alpha) * K_OVER_Q * (
        math.log(t_k / t0) + 1.0
    )


def zero_tc_ratio(cfg: BgrConfig, *, n_area_ratio: float | None = None) -> float:
    """Physical resistor ratio :math:`R_2(T_0)/R_1(T_0)` for exact local zero TC at :math:`T_0`.

    Accounts for Tsividis :math:`dV_{BE}/dT`, the topology PTAT multiplier
    (``1`` for Kuijk/Banba/Malcovati, ``2`` for Brokaw), all three resistor TCs
    (:math:`R_1, R_2, R_3`), systematic offset derivative terms, and finite
    parasitic BJT :math:`\\beta(T)` / base-current voltage error derivatives.
    """
    n_val = cfg.n_area_ratio if n_area_ratio is None else n_area_ratio
    if not math.isfinite(n_val) or n_val <= 1.0:
        raise ValueError("n_area_ratio must be finite and > 1")
    return _solve_zero_tc_ratio(
        t0_k=cfg.t0_k,
        vg0_v=cfg.vg0_v,
        vbe0_v=cfg.vbe0_v,
        eta=cfg.eta,
        alpha=cfg.alpha,
        n_area_ratio=n_val,
        r1_tc_ppm_per_k=cfg.r1_tc_ppm_per_k,
        r2_tc_ppm_per_k=cfg.r2_tc_ppm_per_k,
        r3_tc_ppm_per_k=cfg.r3_tc_ppm_per_k,
        vos_v=cfg.vos_v,
        ptat_gain_mult=cfg.ptat_gain_mult,
        beta_0=cfg.beta_0,
        beta_xtb=cfg.beta_xtb,
        i_branch_a=cfg.i_branch_a,
        r_base_err_ohm=cfg.r_base_err_ohm,
    )


def _checked_resistor_factor(t_k: float, t0_k: float, tc1_ppm: float, tc2_ppm: float, name: str) -> float:
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature t_k must be finite and positive")
    dt = t_k - t0_k
    fac = 1.0 + tc1_ppm * 1.0e-6 * dt + tc2_ppm * 1.0e-6 * dt * dt
    if not math.isfinite(fac) or fac <= 0.0:
        raise ValueError(
            f"{name} temperature factor became non-positive ({fac:.4g}) at T={t_k - 273.15:.2f} C"
        )
    return fac


def r1_factor_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Temperature scaling factor :math:`R_1(T)/R_1(T_0)` with linear TC1 and quadratic TC2."""
    return _checked_resistor_factor(
        t_k, cfg.t0_k, cfg.r1_tc_ppm_per_k, cfg.r1_tc2_ppm_per_k2, "R1"
    )


def r2_factor_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Temperature scaling factor :math:`R_2(T)/R_2(T_0)` with linear TC1 and quadratic TC2."""
    return _checked_resistor_factor(
        t_k, cfg.t0_k, cfg.r2_tc_ppm_per_k, cfg.r2_tc2_ppm_per_k2, "R2"
    )


def r3_factor_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Temperature scaling factor :math:`R_3(T)/R_3(T_0)` with linear TC1 and quadratic TC2."""
    return _checked_resistor_factor(
        t_k, cfg.t0_k, cfg.r3_tc_ppm_per_k, cfg.r3_tc2_ppm_per_k2, "R3"
    )


def beta_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Parasitic BJT current gain :math:`\\beta(T) = \\beta_0 (T/T_0)^{X_{TB}}` (``inf`` if disabled)."""
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature t_k must be finite and positive")
    if cfg.beta_0 <= 0.0:
        return math.inf
    return cfg.beta_0 * ((t_k / cfg.t0_k) ** cfg.beta_xtb)


def alpha_f_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Parasitic BJT forward current transfer ratio :math:`\\alpha_F(T) = \\beta(T)/(\\beta(T)+1)`."""
    beta = beta_at_t(t_k, cfg)
    if math.isinf(beta):
        return 1.0
    return beta / (beta + 1.0)


def v_ib_err_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Base-current induced voltage drop :math:`V_{ib,err}(T) = (I_{branch}/\\beta(T)) R_{base,err}`."""
    if cfg.beta_0 <= 0.0 or cfg.r_base_err_ohm == 0.0:
        return 0.0
    return (cfg.i_branch_a / beta_at_t(t_k, cfg)) * cfg.r_base_err_ohm


def v_curv_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Malcovati/Rincon-Mora 2nd-order curvature compensation voltage :math:`V_{curv}(T)`.

    Defined as :math:`K_{curv}(\\eta - \\alpha)(k/q)[T\\ln(T/T_0) - (T - T_0)]` so both
    :math:`V_{curv}(T_0) = 0` and :math:`dV_{curv}/dT|_{T_0} = 0`, preserving exact zero-TC
    slope at :math:`T_0` while cancelling the Tsividis :math:`T\\ln(T/T_0)` curvature.
    """
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature t_k must be finite and positive")
    if cfg.curv_comp_gain == 0.0:
        return 0.0
    t0 = cfg.t0_k
    return cfg.curv_comp_gain * (cfg.eta - cfg.alpha) * K_OVER_Q * (
        t_k * math.log(t_k / t0) - (t_k - t0)
    )


def ratio_at_t(t_k: float, cfg: BgrConfig, *, m0: float | None = None) -> float:
    """Temperature-dependent physical resistor ratio :math:`R_2(T)/R_1(T)`."""
    r_nom = cfg.effective_r2_over_r1 if m0 is None else m0
    return r_nom * (r2_factor_at_t(t_k, cfg) / r1_factor_at_t(t_k, cfg))


def ptat_gain_at_t(t_k: float, cfg: BgrConfig, *, m0: float | None = None) -> float:
    """Effective PTAT gain :math:`M_{\\text{eff}}(T) = K_{\\text{ptat}} (R_2/R_1)(T) \\alpha_F(T)`."""
    return cfg.ptat_gain_mult * ratio_at_t(t_k, cfg, m0=m0) * alpha_f_at_t(t_k, cfg)


def out_scale_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Temperature-dependent output resistor ratio :math:`K_{out}(T) = R_{3,out}(T)/R_2(T)`."""
    return cfg.out_scale * (r3_factor_at_t(t_k, cfg) / r2_factor_at_t(t_k, cfg))


def trim_factor_for_code(cfg: BgrConfig, code: float) -> float:
    """Evaluate 7-bit ``R3out`` trim gain factor :math:`K_{\\text{trim}}(c)`."""
    mid = float(cfg.trim_center_code)
    u = (code - mid) / max(mid, 1.0)
    return 1.0 + (code - mid) * cfg.trim_lsb_frac + cfg.trim_bow_frac * (u * u)


def core_vref_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Bandgap reference core voltage :math:`V_{bgr}(T)` including curvature comp, beta, & trim."""
    m_eff = ptat_gain_at_t(t_k, cfg)
    dvbe_t = K_OVER_Q * t_k * math.log(cfg.n_area_ratio)
    v_core = (
        vbe_of_t(t_k, cfg)
        + m_eff * dvbe_t
        + (1.0 + m_eff) * cfg.vos_v
        + v_curv_at_t(t_k, cfg)
        + v_ib_err_at_t(t_k, cfg)
    )
    return out_scale_at_t(t_k, cfg) * cfg.trim_factor * v_core


def i_ptat_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Physical PTAT branch current :math:`I_{PTAT}(T) = I_{branch} (T/T_0) / r_1(T)` (A)."""
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature t_k must be finite and positive")
    return cfg.i_branch_a * (t_k / cfg.t0_k) / r1_factor_at_t(t_k, cfg)


def i_ctat_at_t(t_k: float, cfg: BgrConfig) -> float:
    """Physical CTAT branch current :math:`I_{CTAT}(T) = I_{branch} (V_{BE}(T)/V_{BE0}) / r_2(T)` (A)."""
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature t_k must be finite and positive")
    return cfg.i_branch_a * (vbe_of_t(t_k, cfg) / cfg.vbe0_v) / r2_factor_at_t(t_k, cfg)


def i_bias_at_t(
    t_k: float,
    cfg: BgrConfig,
    *,
    vdd_v: float | None = None,
    enabled: bool = True,
    por_high: bool = False,
) -> float:
    """Blended PTAT/CTAT output bias current :math:`I_{bias}(T)` gated by EN/POR and supply rail."""
    if not enabled or por_high:
        return 0.0
    vdd = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
    rail_scale = min(1.0, max(0.0, vdd / max(cfg.vdd_nom_v * 0.5, 0.1)))
    f_ptat = cfg.ibias_ptat_frac
    i_raw = f_ptat * i_ptat_at_t(t_k, cfg) + (1.0 - f_ptat) * i_ctat_at_t(t_k, cfg)
    return max(0.0, i_raw) * rail_scale


def _sigmoid(x: float) -> float:
    """Overflow-safe logistic sigmoid :math:`1 / (1 + e^{-x})`."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def smooth_dropout(v_dc: float, vdd_v: float, *, v_headroom_v: float, sigma_v: float) -> float:
    """Overflow-safe :math:`C^\\infty` smooth dropout ceiling limiter."""
    sig = max(sigma_v, 1.0e-4)
    x_ceil = vdd_v - v_headroom_v
    v_ceil = 0.5 * (x_ceil + abs(x_ceil)) + sig * math.log1p(math.exp(-abs(x_ceil) / sig))
    diff = v_dc - v_ceil
    return 0.5 * (v_dc + v_ceil - abs(diff)) - sig * math.log1p(math.exp(-abs(diff) / sig))


def invert_smooth_dropout(
    v_limited: float,
    vdd_v: float,
    *,
    v_headroom_v: float,
    sigma_v: float,
) -> float:
    """Exact analytical inverse of :func:`smooth_dropout` recovering pre-limiter ``v_dc``."""
    sig = max(sigma_v, 1.0e-4)
    x_ceil = vdd_v - v_headroom_v
    v_ceil = 0.5 * (x_ceil + abs(x_ceil)) + sig * math.log1p(math.exp(-abs(x_ceil) / sig))
    gap = v_ceil - v_limited
    if gap <= 0.0:
        return v_limited
    u = gap / sig
    if u > 40.0:
        return v_limited
    one_minus_exp = -math.expm1(-u)
    if one_minus_exp <= 1.0e-15:
        return v_ceil + 35.0 * sig
    return v_limited - sig * math.log(one_minus_exp)


def smooth_dropout_weights(
    v_dc: float,
    vdd_v: float,
    *,
    v_headroom_v: float,
    sigma_v: float,
) -> tuple[float, float, float]:
    """Return exact partial derivatives ``(dVlim/dVdc, dVlim/dVceil, dVceil/dVdd)``."""
    sig = max(sigma_v, 1.0e-4)
    x_ceil = vdd_v - v_headroom_v
    v_ceil = 0.5 * (x_ceil + abs(x_ceil)) + sig * math.log1p(math.exp(-abs(x_ceil) / sig))
    dvceil_dvdd = _sigmoid(x_ceil / sig)
    diff = v_dc - v_ceil
    w_ceil = _sigmoid(diff / sig)
    w_dc = 1.0 - w_ceil
    return w_dc, w_ceil, dvceil_dvdd


def loop_gain_transfer(
    cfg: BgrConfig,
    frequency_hz: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Return the negative-feedback loop return ratio :math:`T(j\\omega)`.

    Uses the textbook/Spectre ``stb`` sign convention :math:`T(s) = -V_{ret}/V_{inj}`
    where DC phase starts at :math:`0^\\circ` and rolls off toward :math:`-180^\\circ`:

    .. math::
        T(s) = A_0 \\cdot \\frac{1 + s/\\omega_{z1}}
        {(1 + s/\\omega_{p1})(1 + s/\\omega_{p2})(1 + s/\\omega_{p3})}
    """
    omega = 2.0 * np.pi * np.asarray(frequency_hz, dtype=np.float64)
    s = 1j * omega
    a0 = 10.0 ** (cfg.loop_gain_dc_db / 20.0)
    wp1 = 2.0 * np.pi * max(cfg.loop_p1_hz, 1.0e-30)
    wp2 = 2.0 * np.pi * max(cfg.loop_p2_hz, 1.0e-30)
    num = np.ones_like(s, dtype=np.complex128)
    if cfg.loop_z1_hz > 0.0:
        wz1 = 2.0 * np.pi * cfg.loop_z1_hz
        num = num * (1.0 + s / wz1)
    den = (1.0 + s / wp1) * (1.0 + s / wp2)
    if cfg.loop_p3_hz > 0.0:
        wp3 = 2.0 * np.pi * cfg.loop_p3_hz
        den = den * (1.0 + s / wp3)
    return (a0 * num / den).astype(np.complex128)
