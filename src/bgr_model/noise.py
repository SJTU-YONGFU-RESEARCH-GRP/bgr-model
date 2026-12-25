"""Output-referred voltage noise spectrum (behavioral and two-path physical models)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import (
    BOLTZMANN_K,
    ELECTRON_Q,
    K_OVER_Q,
    BgrConfig,
    BgrNoiseConfig,
    BgrTopology,
    NoiseModelMode,
)
from bgr_model.core import log_frequency_sweep
from bgr_model.physics import (
    beta_at_t,
    i_ptat_at_t,
    out_scale_at_t,
    ptat_gain_at_t,
    r1_factor_at_t,
    r2_factor_at_t,
)
from bgr_model.plot_style import (
    FIGSIZE,
    LABEL_SIZE,
    LINE_COLORS,
    LINEWIDTH_MAIN,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)

# Compatible with both NumPy 2.x (np.trapezoid) and NumPy 1.26 (np.trapz)
_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


class PhysicalNoiseBreakdown(TypedDict):
    """Device-level two-path physical noise breakdown at a given operating temperature."""

    temp_c: float
    temp_k: float
    noise_topology_mode: int
    r1_t0_ohm: float
    r1_ohm: float
    r2_ohm: float
    r3_ohm: float
    re_ohm: float
    i_ptat_a: float
    m_eff: float
    k_scale: float
    loop_bw_hz: float
    opamp_white_psd: float
    opamp_flicker_1hz_psd: float
    r1_psd: float
    r_out_psd: float
    q1_q2_psd: float
    q3_psd: float
    mirror_white_psd: float
    mirror_flicker_1hz_psd: float
    loop_white_psd: float
    loop_flicker_1hz_psd: float
    direct_white_psd: float
    direct_flicker_1hz_psd: float
    en_loop_white_v_per_sqrt_hz: float
    en_loop_flicker_1hz_v_per_sqrt_hz: float
    en_direct_white_v_per_sqrt_hz: float
    en_direct_flicker_1hz_v_per_sqrt_hz: float
    en_midband_white_v_per_sqrt_hz: float
    shares_white_pct: dict[str, float]


class NoiseSimulationResult(TypedDict):
    """Noise spectrum simulation bundle."""

    frequency_hz: NDArray[np.float64]
    en_v_per_sqrt_hz: NDArray[np.float64]
    en_1hz_v_per_sqrt_hz: float
    en_white_v_per_sqrt_hz: float
    flicker_corner_hz: float
    integrated_noise_v: float
    source: str
    breakdown: PhysicalNoiseBreakdown | None


def noise_topology_mode(cfg: BgrConfig) -> int:
    """Return integer physical noise topology code shared across Python, ngspice, and Verilog-A.

    - ``0``: Voltage-mode BGR (Kuijk / Brokaw, ``has_output_bjt=False``)
    - ``1``: Current-mode BGR with independent ``R3out`` (Banba / Malcovati)
    - ``2``: 3-branch current-mirror BGR with dedicated output BJT ``Q3``
    """
    if cfg.noise.has_output_bjt:
        return 2
    if cfg.topology in (BgrTopology.BANBA, BgrTopology.MALCOVATI):
        return 1
    return 0


def resolve_noise_loop_bw_hz(cfg: BgrConfig) -> float:
    """Return effective 1st-order loop noise low-pass bandwidth :math:`f_{bw,loop}` (Hz)."""
    if cfg.noise.loop_bw_hz is not None:
        return float(cfg.noise.loop_bw_hz)
    a0 = 10.0 ** (cfg.loop_gain_dc_db / 20.0)
    return float(cfg.loop_p1_hz * a0)


def resolve_r1_t0_ohm(cfg: BgrConfig) -> float:
    """Return nominal PTAT resistor :math:`R_1(T_0)` (Ohm), auto-derived if unset."""
    if cfg.noise.r1_ohm is not None:
        return float(cfg.noise.r1_ohm)
    if cfg.i_branch_a <= 0.0:
        raise ValueError("cannot derive R1(T0) when i_branch_a <= 0; specify r1_ohm explicitly")
    dvbe0 = K_OVER_Q * cfg.t0_k * math.log(cfg.n_area_ratio)
    return float(dvbe0 / cfg.i_branch_a)


def resolve_physical_noise(
    cfg: BgrConfig,
    *,
    temp_c: float | None = None,
) -> PhysicalNoiseBreakdown:
    """Evaluate device-level two-path physical noise PSDs and percentage shares at ``temp_c``."""
    t_c = cfg.t0_c if temp_c is None else float(temp_c)
    t_k = t_c + 273.15
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("temperature must be finite and above absolute zero")
    if cfg.i_branch_a <= 0.0:
        raise ValueError("physical noise evaluation requires i_branch_a > 0")

    topo_mode = noise_topology_mode(cfg)
    r1_t0 = resolve_r1_t0_ohm(cfg)
    r1_fac = r1_factor_at_t(t_k, cfg)
    r2_fac = r2_factor_at_t(t_k, cfg)
    r1_t = r1_t0 * r1_fac
    r2_t = r1_t0 * cfg.effective_r2_over_r1 * r2_fac
    k_scale = out_scale_at_t(t_k, cfg) * cfg.trim_factor
    r3_t = r2_t * k_scale
    m_eff = ptat_gain_at_t(t_k, cfg)

    i_ptat = i_ptat_at_t(t_k, cfg)
    vt_t = K_OVER_Q * t_k
    re_t = vt_t / i_ptat
    four_kt = 4.0 * BOLTZMANN_K * t_k

    rb = cfg.noise.bjt_rb_ohm
    beta_t = beta_at_t(t_k, cfg)
    s_ib_shot = 0.0 if math.isinf(beta_t) else (2.0 * ELECTRON_Q * (i_ptat / beta_t) * rb * rb)
    s_bjt_unit = 2.0 * BOLTZMANN_K * t_k * re_t + four_kt * rb + s_ib_shot

    g0 = k_scale * m_eff
    g1 = k_scale * (1.0 + m_eff)
    g_op = g0 if topo_mode == 2 else g1

    noise = cfg.noise
    if not noise.enable_noise:
        zero_shares = {
            "opamp": 0.0,
            "r1": 0.0,
            "r_out": 0.0,
            "q1_q2": 0.0,
            "q3": 0.0,
            "mirror": 0.0,
        }
        return PhysicalNoiseBreakdown(
            temp_c=t_c,
            temp_k=t_k,
            noise_topology_mode=topo_mode,
            r1_t0_ohm=r1_t0,
            r1_ohm=r1_t,
            r2_ohm=r2_t,
            r3_ohm=r3_t,
            re_ohm=re_t,
            i_ptat_a=i_ptat,
            m_eff=m_eff,
            k_scale=k_scale,
            loop_bw_hz=resolve_noise_loop_bw_hz(cfg),
            opamp_white_psd=0.0,
            opamp_flicker_1hz_psd=0.0,
            r1_psd=0.0,
            r_out_psd=0.0,
            q1_q2_psd=0.0,
            q3_psd=0.0,
            mirror_white_psd=0.0,
            mirror_flicker_1hz_psd=0.0,
            loop_white_psd=0.0,
            loop_flicker_1hz_psd=0.0,
            direct_white_psd=0.0,
            direct_flicker_1hz_psd=0.0,
            en_loop_white_v_per_sqrt_hz=0.0,
            en_loop_flicker_1hz_v_per_sqrt_hz=0.0,
            en_direct_white_v_per_sqrt_hz=0.0,
            en_direct_flicker_1hz_v_per_sqrt_hz=0.0,
            en_midband_white_v_per_sqrt_hz=0.0,
            shares_white_pct=zero_shares,
        )

    opamp_white_psd = (g_op**2) * (noise.opamp_en_white_v_per_sqrt_hz**2)
    opamp_flicker_1hz_psd = (g_op**2) * (noise.opamp_en_flicker_1hz_v_per_sqrt_hz**2)
    r1_psd = (g0**2) * four_kt * r1_t

    if topo_mode == 2:
        q1_q2_psd = (2.0 * g0 * g0) * s_bjt_unit
        q3_psd = (k_scale**2) * s_bjt_unit
        r_out_psd = (k_scale**2) * four_kt * r2_t
    elif topo_mode == 1:
        q1_q2_psd = (g1 * g1 + g0 * g0) * s_bjt_unit
        q3_psd = 0.0
        r_out_psd = (k_scale**2) * four_kt * r2_t + four_kt * r3_t
    else:
        q1_q2_psd = (g1 * g1 + g0 * g0) * s_bjt_unit
        q3_psd = 0.0
        r_out_psd = (k_scale**2) * four_kt * r2_t

    mirror_white_psd = (g0**2) * (noise.mirror_en_white_v_per_sqrt_hz**2)
    mirror_flicker_1hz_psd = (g0**2) * (noise.mirror_en_flicker_1hz_v_per_sqrt_hz**2)

    loop_white_psd = opamp_white_psd + r1_psd + q1_q2_psd + mirror_white_psd
    loop_flicker_1hz_psd = opamp_flicker_1hz_psd + mirror_flicker_1hz_psd
    direct_white_psd = r_out_psd + q3_psd
    direct_flicker_1hz_psd = 0.0

    total_midband_white_psd = loop_white_psd + direct_white_psd
    if total_midband_white_psd > 0.0:
        inv_tot = 100.0 / total_midband_white_psd
        shares = {
            "opamp": opamp_white_psd * inv_tot,
            "r1": r1_psd * inv_tot,
            "r_out": r_out_psd * inv_tot,
            "q1_q2": q1_q2_psd * inv_tot,
            "q3": q3_psd * inv_tot,
            "mirror": mirror_white_psd * inv_tot,
        }
    else:
        shares = {
            "opamp": 0.0,
            "r1": 0.0,
            "r_out": 0.0,
            "q1_q2": 0.0,
            "q3": 0.0,
            "mirror": 0.0,
        }

    return PhysicalNoiseBreakdown(
        temp_c=t_c,
        temp_k=t_k,
        noise_topology_mode=topo_mode,
        r1_t0_ohm=r1_t0,
        r1_ohm=r1_t,
        r2_ohm=r2_t,
        r3_ohm=r3_t,
        re_ohm=re_t,
        i_ptat_a=i_ptat,
        m_eff=m_eff,
        k_scale=k_scale,
        loop_bw_hz=resolve_noise_loop_bw_hz(cfg),
        opamp_white_psd=opamp_white_psd,
        opamp_flicker_1hz_psd=opamp_flicker_1hz_psd,
        r1_psd=r1_psd,
        r_out_psd=r_out_psd,
        q1_q2_psd=q1_q2_psd,
        q3_psd=q3_psd,
        mirror_white_psd=mirror_white_psd,
        mirror_flicker_1hz_psd=mirror_flicker_1hz_psd,
        loop_white_psd=loop_white_psd,
        loop_flicker_1hz_psd=loop_flicker_1hz_psd,
        direct_white_psd=direct_white_psd,
        direct_flicker_1hz_psd=direct_flicker_1hz_psd,
        en_loop_white_v_per_sqrt_hz=math.sqrt(max(loop_white_psd, 0.0)),
        en_loop_flicker_1hz_v_per_sqrt_hz=math.sqrt(max(loop_flicker_1hz_psd, 0.0)),
        en_direct_white_v_per_sqrt_hz=math.sqrt(max(direct_white_psd, 0.0)),
        en_direct_flicker_1hz_v_per_sqrt_hz=math.sqrt(max(direct_flicker_1hz_psd, 0.0)),
        en_midband_white_v_per_sqrt_hz=math.sqrt(max(total_midband_white_psd, 0.0)),
        shares_white_pct=shares,
    )


def physical_noise_spectrum_components(
    frequency_hz: NDArray[np.float64],
    cfg: BgrConfig,
    *,
    temp_c: float | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Return output-referred voltage noise density curves (V/sqrt(Hz)) per physical contributor."""
    f = np.maximum(np.asarray(frequency_hz, dtype=np.float64), 1.0e-30)
    bd = resolve_physical_noise(cfg, temp_c=temp_c)
    if not cfg.noise.enable_noise:
        zeros = np.zeros_like(f, dtype=np.float64)
        return {
            "total": zeros,
            "opamp": zeros.copy(),
            "resistors": zeros.copy(),
            "bjt": zeros.copy(),
            "mirror": zeros.copy(),
            "loop": zeros.copy(),
            "direct": zeros.copy(),
        }

    ef = cfg.noise.en_flicker_ef
    inv_f_ef = 1.0 / (f**ef)
    h_loop_sq = 1.0 / (1.0 + (f / max(bd["loop_bw_hz"], 1.0e-30)) ** 2)
    h_out_sq = (
        1.0 / (1.0 + (f / cfg.noise.en_lp_pole_hz) ** 2)
        if cfg.noise.en_lp_pole_hz > 0.0
        else np.ones_like(f)
    )

    opamp_psd = h_out_sq * h_loop_sq * (
        bd["opamp_white_psd"] + bd["opamp_flicker_1hz_psd"] * inv_f_ef
    )
    res_psd = h_out_sq * (h_loop_sq * bd["r1_psd"] + bd["r_out_psd"])
    bjt_psd = h_out_sq * (h_loop_sq * bd["q1_q2_psd"] + bd["q3_psd"])
    mirror_psd = h_out_sq * h_loop_sq * (
        bd["mirror_white_psd"] + bd["mirror_flicker_1hz_psd"] * inv_f_ef
    )
    loop_psd = h_out_sq * h_loop_sq * (
        bd["loop_white_psd"] + bd["loop_flicker_1hz_psd"] * inv_f_ef
    )
    direct_psd = h_out_sq * (bd["direct_white_psd"] + bd["direct_flicker_1hz_psd"] * inv_f_ef)
    total_psd = loop_psd + direct_psd

    return {
        "total": np.sqrt(np.maximum(total_psd, 0.0)).astype(np.float64),
        "opamp": np.sqrt(np.maximum(opamp_psd, 0.0)).astype(np.float64),
        "resistors": np.sqrt(np.maximum(res_psd, 0.0)).astype(np.float64),
        "bjt": np.sqrt(np.maximum(bjt_psd, 0.0)).astype(np.float64),
        "mirror": np.sqrt(np.maximum(mirror_psd, 0.0)).astype(np.float64),
        "loop": np.sqrt(np.maximum(loop_psd, 0.0)).astype(np.float64),
        "direct": np.sqrt(np.maximum(direct_psd, 0.0)).astype(np.float64),
    }


def flicker_corner_hz(
    noise: BgrNoiseConfig,
    *,
    cfg: BgrConfig | None = None,
    temp_c: float | None = None,
) -> float:
    """Return analytical flicker corner frequency where midband white and 1/f PSDs match."""
    if noise.mode == NoiseModelMode.PHYSICAL:
        if cfg is None:
            raise ValueError("flicker_corner_hz requires cfg when noise.mode == PHYSICAL")
        eff_cfg = cfg if noise == cfg.noise else replace(cfg, noise=noise)
        bd = resolve_physical_noise(eff_cfg, temp_c=temp_c)
        en_w = bd["en_midband_white_v_per_sqrt_hz"]
        en_f = math.sqrt(max(bd["loop_flicker_1hz_psd"] + bd["direct_flicker_1hz_psd"], 0.0))
        if en_w <= 0.0 or en_f <= 0.0:
            return 0.0
        ef = max(noise.en_flicker_ef, 1.0e-30)
        return float((en_f / en_w) ** (2.0 / ef))

    if noise.en_white_v_per_sqrt_hz <= 0.0 or noise.en_flicker_1hz_v_per_sqrt_hz <= 0.0:
        return 0.0
    ratio = noise.en_flicker_1hz_v_per_sqrt_hz / noise.en_white_v_per_sqrt_hz
    ef = max(noise.en_flicker_ef, 1.0e-30)
    return float(ratio ** (2.0 / ef))


def output_noise_density(
    frequency_hz: NDArray[np.float64],
    noise: BgrNoiseConfig,
    *,
    cfg: BgrConfig | None = None,
    temp_c: float | None = None,
) -> NDArray[np.float64]:
    """Return output-referred noise voltage density (V/sqrt(Hz))."""
    f = np.maximum(np.asarray(frequency_hz, dtype=np.float64), 1.0e-30)
    if not noise.enabled:
        return np.zeros_like(f)
    if noise.mode == NoiseModelMode.PHYSICAL:
        if cfg is None:
            raise ValueError("output_noise_density requires cfg when noise.mode == PHYSICAL")
        eff_cfg = cfg if noise == cfg.noise else replace(cfg, noise=noise)
        return physical_noise_spectrum_components(f, eff_cfg, temp_c=temp_c)["total"]

    white = noise.en_white_v_per_sqrt_hz
    flicker = noise.en_flicker_1hz_v_per_sqrt_hz / (f ** (noise.en_flicker_ef / 2.0))
    psd = white**2 + flicker**2
    if noise.en_lp_pole_hz > 0.0:
        psd = psd / (1.0 + (f / noise.en_lp_pole_hz) ** 2)
    return np.sqrt(np.maximum(psd, 0.0)).astype(np.float64)


def integrate_noise_rms(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
) -> float:
    """Integrate noise density squared via NumPy ``trapezoid`` to RMS voltage (V_rms)."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    en = np.asarray(en_v_per_sqrt_hz, dtype=np.float64)
    if len(f) < 2:
        return 0.0
    power = float(_TRAPEZOID(en**2, f))
    return float(np.sqrt(max(power, 0.0)))


def _extract_midband_white_floor(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    *,
    max_pole_hz: float | None = None,
    fallback_white: float | None = None,
) -> float:
    """Extract midband white-noise plateau from a spectrum that may roll off at high frequency.

    Restricts plateau search below ``max_pole_hz`` (when known) so narrow-band loops cannot
    mistake the post-roll-off direct-path floor for the midband white plateau. When 1/f and
    the HF roll-off overlap with no flat segment below ``max_pole_hz``, falls back to
    ``fallback_white`` (if provided) or the flattest pre-pole segment.
    """
    if len(frequency_hz) == 0:
        return 0.0
    if len(frequency_hz) < 3 or np.all(en_v_per_sqrt_hz <= 0.0):
        return float(en_v_per_sqrt_hz[-1])

    pos = (frequency_hz > 0.0) & (en_v_per_sqrt_hz > 0.0)
    if int(np.count_nonzero(pos)) < 3:
        return float(en_v_per_sqrt_hz[-1])

    f_pos = frequency_hz[pos]
    lf = np.log10(f_pos)
    le = np.log10(en_v_per_sqrt_hz[pos])
    en_pos = en_v_per_sqrt_hz[pos]
    dlf = np.diff(lf)
    valid = dlf > 0.0
    if not np.any(valid):
        return float(en_pos[-1])
    slopes = np.diff(le) / np.where(valid, dlf, 1.0)

    # Restrict search below the lowest HF roll-off pole when provided
    search_mask = valid.copy()
    if max_pole_hz is not None and max_pole_hz > 0.0:
        pre_pole = valid & (f_pos[1:] <= max_pole_hz)
        if np.any(pre_pole):
            search_mask = pre_pole
        elif fallback_white is not None and fallback_white > 0.0:
            return float(fallback_white)

    # First contiguous flat segment within search_mask (lowest-frequency midband plateau)
    flat_thresh = 0.08
    flat_idx = np.flatnonzero(search_mask & (np.abs(slopes) <= flat_thresh))
    if len(flat_idx) > 0:
        seg = [int(flat_idx[0])]
        for idx in flat_idx[1:]:
            if int(idx) == seg[-1] + 1:
                seg.append(int(idx))
            else:
                break
        best_seg_idx = min(seg, key=lambda i: abs(float(slopes[i])))
        return float(math.sqrt(float(en_pos[best_seg_idx]) * float(en_pos[best_seg_idx + 1])))

    # Narrow-band overlap (1/f meets HF roll-off with no flat plateau): use analytical fallback
    if fallback_white is not None and fallback_white > 0.0:
        return float(fallback_white)

    valid_idx = np.flatnonzero(search_mask)
    best_i = int(valid_idx[int(np.argmin(np.abs(slopes[valid_idx])))])
    return float(math.sqrt(float(en_pos[best_i]) * float(en_pos[best_i + 1])))


def _estimate_flicker_corner_from_curve(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    en_white: float,
) -> float:
    """Extract flicker corner where ``en(f) = sqrt(2) * en_white`` in log-log space."""
    if en_white <= 0.0 or len(frequency_hz) < 2:
        return 0.0
    target = np.sqrt(2.0) * en_white
    if en_v_per_sqrt_hz[0] <= target:
        return 0.0
    for idx in range(len(frequency_hz) - 1):
        y0 = float(en_v_per_sqrt_hz[idx])
        y1 = float(en_v_per_sqrt_hz[idx + 1])
        if y0 >= target >= y1 and y0 > y1 > 0.0:
            lf0 = np.log10(max(float(frequency_hz[idx]), 1.0e-30))
            lf1 = np.log10(max(float(frequency_hz[idx + 1]), 1.0e-30))
            ly0, ly1, lyt = np.log10(y0), np.log10(y1), np.log10(target)
            frac = (lyt - ly0) / (ly1 - ly0)
            return float(10.0 ** (lf0 + frac * (lf1 - lf0)))
    return 0.0


def build_noise_result(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    *,
    source: str,
    has_hf_rolloff: bool = False,
    breakdown: PhysicalNoiseBreakdown | None = None,
    hf_pole_hz: float | None = None,
) -> NoiseSimulationResult:
    """Compute scalar noise metrics from simulated ``(frequency_hz, en)`` arrays."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    en = np.asarray(en_v_per_sqrt_hz, dtype=np.float64)
    order = np.argsort(f)
    f = f[order]
    en = en[order]
    log_f = np.log10(np.maximum(f, 1.0e-30))
    en_1hz = float(np.interp(0.0, log_f, en))
    # De-embed known output low-pass pole so midband white floor & flicker corner
    # are unbiased even when en_lp_pole_hz is near or below the flicker corner.
    en_deemb = (
        (en * np.sqrt(1.0 + (f / hf_pole_hz) ** 2)).astype(np.float64)
        if (hf_pole_hz is not None and hf_pole_hz > 0.0)
        else en
    )
    if has_hf_rolloff:
        max_pole = breakdown["loop_bw_hz"] if (breakdown and breakdown["loop_bw_hz"] > 0.0) else None
        fb_white = (
            breakdown["en_midband_white_v_per_sqrt_hz"]
            if (breakdown is not None and np.any(en > 0.0))
            else None
        )
        en_white = _extract_midband_white_floor(
            f, en_deemb, max_pole_hz=max_pole, fallback_white=fb_white
        )
    else:
        # High-frequency asymptote gives white noise floor (exact legacy behavioral rule)
        en_white = float(en_deemb[-1])
    fc = _estimate_flicker_corner_from_curve(f, en_deemb, en_white)
    rms = integrate_noise_rms(f, en)
    return NoiseSimulationResult(
        frequency_hz=f,
        en_v_per_sqrt_hz=en,
        en_1hz_v_per_sqrt_hz=en_1hz,
        en_white_v_per_sqrt_hz=en_white,
        flicker_corner_hz=fc,
        integrated_noise_v=rms,
        source=source,
        breakdown=breakdown,
    )


def simulate_noise(
    cfg: BgrConfig,
    *,
    temp_c: float | None = None,
) -> NoiseSimulationResult:
    """Simulate output-referred noise spectrum in Python (behavioral or physical)."""
    f = log_frequency_sweep(cfg.sweep.f_start_hz, cfg.sweep.f_stop_hz, cfg.sweep.points_per_decade)
    lp_pole = cfg.noise.en_lp_pole_hz if cfg.noise.en_lp_pole_hz > 0.0 else None
    if cfg.noise.is_physical:
        bd = resolve_physical_noise(cfg, temp_c=temp_c)
        en = output_noise_density(f, cfg.noise, cfg=cfg, temp_c=temp_c)
        return build_noise_result(
            f, en, source="python", has_hf_rolloff=True, breakdown=bd, hf_pole_hz=lp_pole
        )
    en = output_noise_density(f, cfg.noise)
    return build_noise_result(
        f,
        en,
        source="python",
        has_hf_rolloff=cfg.noise.en_lp_pole_hz > 0.0,
        breakdown=None,
        hf_pole_hz=lp_pole,
    )


def plot_noise_spectrum(
    result: NoiseSimulationResult,
    path: Path,
    *,
    cfg: BgrConfig | None = None,
    temp_c: float | None = None,
) -> Path:
    """Plot output noise spectral density vs frequency (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    f = result["frequency_hz"]
    en = result["en_v_per_sqrt_hz"]
    mask = (f > 0.0) & (en > 0.0)
    if np.any(mask):
        ax.loglog(
            f[mask],
            en[mask] * 1.0e9,
            color=LINE_COLORS["primary"],
            lw=LINEWIDTH_MAIN,
            label="Total output noise",
        )
        if cfg is not None and cfg.noise.is_physical and cfg.noise.enabled:
            comps = physical_noise_spectrum_components(f[mask], cfg, temp_c=temp_c)
            overlay_specs = (
                ("opamp", "Op-Amp", LINE_COLORS.get("secondary", "#d95f02"), "--"),
                ("resistors", "Resistors", LINE_COLORS.get("tertiary", "#1b9e77"), "-."),
                ("bjt", "BJT", LINE_COLORS.get("quaternary", "#7570b3"), ":"),
                ("mirror", "Current mirror", "#e7298a", "--"),
            )
            for key, label, color, ls in overlay_specs:
                curve = comps[key]
                if np.any(curve > 0.0):
                    ax.loglog(
                        f[mask],
                        curve * 1.0e9,
                        color=color,
                        lw=1.3,
                        ls=ls,
                        alpha=0.9,
                        label=label,
                    )
    else:
        ax.plot(
            f,
            en * 1.0e9,
            color=LINE_COLORS["primary"],
            lw=LINEWIDTH_MAIN,
            label="Output noise",
        )
    ax.set_xlabel("Frequency (Hz)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Noise Density (nV/√Hz)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Output Noise Spectrum", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
