"""True zero-replay ngspice simulation engine for all 10 BGR characterization benches."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from bgr_model.config import K_OVER_Q, BgrConfig
from bgr_model.core import IbiasSweepResult, build_ibias_sweep_result
from bgr_model.dropout import DropoutResult, build_dropout_result
from bgr_model.io import (
    read_ngspice_wrdata_complex,
    read_ngspice_wrdata_multi,
    read_ngspice_wrdata_real,
)
from bgr_model.line_reg import LineRegResult, build_line_reg_result
from bgr_model.load_reg import LoadRegResult, build_load_reg_result
from bgr_model.mismatch import (
    MismatchDraw,
    MismatchResult,
    build_mismatch_result,
    generate_mismatch_draws,
    select_optimal_trim_code,
)
from bgr_model.noise import NoiseSimulationResult, build_noise_result, resolve_physical_noise
from bgr_model.psrr import PsrrSimulationResult, build_psrr_result, psrr_db_from_transfer
from bgr_model.stability import (
    StabilityResult,
    build_stability_result,
    return_ratio_from_measured,
)
from bgr_model.startup import (
    DeadlockEscapeResult,
    StartupResult,
    build_deadlock_escape_result,
    build_startup_result,
)
from bgr_model.temp import TempSweepResult, build_temp_sweep_result
from bgr_model.trim import TrimSweepResult, build_trim_result

_BOLTZMANN_K = 1.380649e-23


class NgspiceNotFoundError(RuntimeError):
    """Raised when ngspice is not available on PATH."""


def find_ngspice_executable() -> str:
    """Return ngspice binary path or raise ``NgspiceNotFoundError``."""
    for name in ("ngspice", "ngspice-shared"):
        found = shutil.which(name)
        if found:
            return found
    raise NgspiceNotFoundError("ngspice not found on PATH.")


def _fmt(value: float) -> str:
    """Format a float with full SPICE precision."""
    return f"{value:.12g}"


def _core_param_block(cfg: BgrConfig) -> str:
    """Emit shared physical BGR SPICE parameters."""
    return "\n".join(
        [
            f".param T0_K={_fmt(cfg.t0_k)}",
            f".param K_OVER_Q={_fmt(K_OVER_Q)}",
            f".param VG0_V={_fmt(cfg.vg0_v)}",
            f".param VBE0_V={_fmt(cfg.vbe0_v)}",
            f".param ETA={_fmt(cfg.eta)}",
            f".param ALPHA={_fmt(cfg.alpha)}",
            f".param N_AREA={_fmt(cfg.n_area_ratio)}",
            f".param PTAT_MULT={_fmt(cfg.ptat_gain_mult)}",
            f".param M0={_fmt(cfg.effective_r2_over_r1)}",
            f".param R1_TC={_fmt(cfg.r1_tc_ppm_per_k * 1.0e-6)}",
            f".param R2_TC={_fmt(cfg.r2_tc_ppm_per_k * 1.0e-6)}",
            f".param R3_TC={_fmt(cfg.r3_tc_ppm_per_k * 1.0e-6)}",
            f".param R1_TC2={_fmt(cfg.r1_tc2_ppm_per_k2 * 1.0e-6)}",
            f".param R2_TC2={_fmt(cfg.r2_tc2_ppm_per_k2 * 1.0e-6)}",
            f".param R3_TC2={_fmt(cfg.r3_tc2_ppm_per_k2 * 1.0e-6)}",
            f".param CURV_COMP_GAIN={_fmt(cfg.curv_comp_gain)}",
            f".param BETA_0={_fmt(cfg.beta_0)}",
            f".param BETA_XTB={_fmt(cfg.beta_xtb)}",
            f".param I_BRANCH_A={_fmt(cfg.i_branch_a)}",
            f".param R_BASE_ERR={_fmt(cfg.r_base_err_ohm)}",
            f".param IBIAS_PTAT_FRAC={_fmt(cfg.ibias_ptat_frac)}",
            f".param VOS_V={_fmt(cfg.vos_v)}",
            f".param OUT_SCALE={_fmt(cfg.out_scale)}",
            f".param K_TRIM={_fmt(cfg.trim_factor)}",
            f".param TRIM_MID={_fmt(float(cfg.trim_center_code))}",
            f".param TRIM_LSB={_fmt(cfg.trim_lsb_frac)}",
            f".param TRIM_BOW={_fmt(cfg.trim_bow_frac)}",
            f".param VDD_NOM={_fmt(cfg.vdd_nom_v)}",
            f".param LINE_REG={_fmt(cfg.effective_line_reg_v_per_v)}",
            f".param V_HEADROOM={_fmt(cfg.v_headroom_v)}",
            f".param SIG_DO={_fmt(max(cfg.v_dropout_smooth_v, 1.0e-4))}",
            f".param R_OUT={_fmt(cfg.r_out_ohm)}",
            f".param IQ_A={_fmt(cfg.iq_a)}",
            f".param IQ_TC={_fmt(cfg.iq_tc_a_per_c)}",
            f".param IQ_OFF_A={_fmt(cfg.iq_off_a)}",
            f".param TAU_START={_fmt(cfg.tau_start_s)}",
            f".param V_INIT={_fmt(cfg.v_init_v)}",
        ]
    )


def _dc_core_subcircuit_lines(*, trim_expr: str = "K_TRIM") -> str:
    """Emit behavioral ngspice core nodes (Tsividis VBE + TC2 + curv comp + beta + dropout)."""
    return f"""* Tsividis VBE(T), quadratic resistor TCs, curvature comp, finite beta(T), smooth dropout
Btk n_tk 0 V={{ temper + 273.15 }}
Bvbe n_vbe 0 V={{ VG0_V - (VG0_V - VBE0_V)*(V(n_tk)/T0_K) - (ETA - ALPHA)*K_OVER_Q*V(n_tk)*ln(V(n_tk)/T0_K) }}
Br1 n_r1 0 V={{ max(1 + R1_TC*(V(n_tk) - T0_K) + R1_TC2*pow(V(n_tk) - T0_K, 2), 1e-6) }}
Br2 n_r2 0 V={{ max(1 + R2_TC*(V(n_tk) - T0_K) + R2_TC2*pow(V(n_tk) - T0_K, 2), 1e-6) }}
Br3 n_r3 0 V={{ max(1 + R3_TC*(V(n_tk) - T0_K) + R3_TC2*pow(V(n_tk) - T0_K, 2), 1e-6) }}
Bbeta n_beta 0 V={{ BETA_0 > 0 ? BETA_0 * pow(V(n_tk)/T0_K, BETA_XTB) : 1.0 }}
Baf n_af 0 V={{ BETA_0 > 0 ? V(n_beta) / (V(n_beta) + 1.0) : 1.0 }}
Bvib n_vib 0 V={{ BETA_0 > 0 ? (I_BRANCH_A / V(n_beta)) * R_BASE_ERR : 0.0 }}
Bvcurv n_vcurv 0 V={{ CURV_COMP_GAIN * (ETA - ALPHA) * K_OVER_Q * (V(n_tk)*ln(V(n_tk)/T0_K) - (V(n_tk) - T0_K)) }}
Bm n_m 0 V={{ PTAT_MULT * M0 * (V(n_r2) / V(n_r1)) * V(n_af) }}
Bkout n_kout 0 V={{ OUT_SCALE * (V(n_r3) / V(n_r2)) }}
Bvdc n_vdc 0 V={{ V(n_kout)*({trim_expr})*(V(n_vbe) + V(n_m)*K_OVER_Q*V(n_tk)*ln(N_AREA) + (1 + V(n_m))*VOS_V + V(n_vcurv) + V(n_vib)) + LINE_REG*(V(vdd) - VDD_NOM) }}
Bxceil n_xceil 0 V={{ V(vdd) - V_HEADROOM }}
Bvceil n_vceil 0 V={{ 0.5*(V(n_xceil) + abs(V(n_xceil))) + SIG_DO*ln(1 + exp(-abs(V(n_xceil))/SIG_DO)) }}
Bdiff n_diff 0 V={{ V(n_vdc) - V(n_vceil) }}
Bvlim n_vlim 0 V={{ 0.5*(V(n_vdc) + V(n_vceil) - abs(V(n_diff))) - SIG_DO*ln(1 + exp(-abs(V(n_diff))/SIG_DO)) }}"""


def render_dc_netlist(cfg: BgrConfig, *, sweep_kind: str, wrdata_name: str) -> str:
    """Render a native ngspice DC sweep deck (``temp``, ``line``, ``load``, ``dropout``)."""
    if sweep_kind == "temp":
        start = cfg.sweep.temp_start_c
        stop = cfg.sweep.temp_stop_c
        if stop <= start or cfg.sweep.temp_points < 2:
            raise ValueError("temp sweep requires temp_stop_c > temp_start_c and temp_points >= 2")
        step = (stop - start) / (cfg.sweep.temp_points - 1)
        dc_cmd = f"dc temp {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    elif sweep_kind == "line":
        start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
        stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
        if stop <= start or cfg.sweep.vdd_points < 2:
            raise ValueError("line sweep requires vdd_stop > vdd_start and vdd_points >= 2")
        step = (stop - start) / (cfg.sweep.vdd_points - 1)
        dc_cmd = f"dc Vdd {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    elif sweep_kind == "load":
        start = 0.0
        stop = cfg.sweep.i_load_max_a
        if stop <= start or cfg.sweep.i_load_points < 2:
            raise ValueError("load sweep requires i_load_max_a > 0 and i_load_points >= 2")
        step = stop / (cfg.sweep.i_load_points - 1)
        dc_cmd = f"dc Iload {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    elif sweep_kind == "dropout":
        start = cfg.sweep.vdd_dropout_start_v
        stop = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_stop_scale
        if stop <= start or cfg.sweep.vdd_dropout_points < 2:
            raise ValueError("dropout sweep requires stop > start and vdd_dropout_points >= 2")
        step = (stop - start) / (cfg.sweep.vdd_dropout_points - 1)
        dc_cmd = f"dc Vdd {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    else:
        raise ValueError(f"Unsupported DC sweep kind: {sweep_kind}")

    return f"""* configurable_bgr ngspice DC sweep ({sweep_kind})
{_core_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Ven en 0 dc {_fmt(cfg.vdd_nom_v)}
Vpor por 0 dc 0
{_dc_core_subcircuit_lines()}
Benact n_en 0 V={{ 0.5*(1 + tanh((V(en) - 0.5)/0.02)) * 0.5*(1 + tanh((0.5 - V(por))/0.02)) }}
Bvint n_int 0 V={{ V(n_vlim)*V(n_en) + V_INIT*(1 - V(n_en)) }}
Rout n_int vref {{R_OUT}} noisy=0
Iload vref 0 dc 0
.options reltol=1e-7 abstol=1e-12 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  set numdgt=12
  {dc_cmd}
  set wr_singlescale
  wrdata {wrdata_name} v(vref)
  quit
.endc
.end
"""


def render_trim_netlist(cfg: BgrConfig, *, wrdata_name: str) -> str:
    """Render a native ngspice 7-bit R3out trim DC sweep deck."""
    max_code = (1 << cfg.trim_bits) - 1
    return f"""* configurable_bgr ngspice {cfg.trim_bits}-bit R3out trim sweep
{_core_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Ven en 0 dc {_fmt(cfg.vdd_nom_v)}
Vpor por 0 dc 0
Vcode n_code 0 dc {int(cfg.trim_center_code)}
Bktrim n_ktrim 0 V={{ 1 + (V(n_code) - TRIM_MID)*TRIM_LSB + TRIM_BOW*pow((V(n_code) - TRIM_MID)/TRIM_MID, 2) }}
{_dc_core_subcircuit_lines(trim_expr="V(n_ktrim)")}
Benact n_en 0 V={{ 0.5*(1 + tanh((V(en) - 0.5)/0.02)) * 0.5*(1 + tanh((0.5 - V(por))/0.02)) }}
Bvint n_int 0 V={{ V(n_vlim)*V(n_en) + V_INIT*(1 - V(n_en)) }}
Rout n_int vref {{R_OUT}} noisy=0
Rload vref 0 1e12 noisy=0
.options reltol=1e-7 abstol=1e-12 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  set numdgt=12
  dc Vcode 0 {max_code} 1
  set wr_singlescale
  wrdata {wrdata_name} v(vref)
  quit
.endc
.end
"""


def render_psrr_netlist(
    cfg: BgrConfig,
    *,
    wrdata_name: str,
    vdd_v: float | None = None,
    temp_c: float | None = None,
) -> str:
    """Render a native ngspice AC PSRR deck including smooth-dropout operating-point slope."""
    vdd_op = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
    temp_op = cfg.t0_c if temp_c is None else float(temp_c)
    wp = 2.0 * math.pi * max(cfg.line_pole_hz, 1.0e-30)
    c_p = 1.0 / wp
    k_psrr = cfg.psrr_linear

    stage_lines: list[str] = []
    if cfg.psrr_zero_hz > 0.0:
        ratio_pz = cfg.line_pole_hz / cfg.psrr_zero_hz
        order = max(1, min(int(cfg.psrr_order), 3))
        prev = "n_dvdd"
        for idx in range(1, order + 1):
            lp_node = f"n_lp{idx}"
            mid_node = f"n_mid{idx}"
            out_node = f"n_s{idx}"
            stage_lines.extend(
                [
                    f"Rp{idx} {prev} {lp_node} 1.0 noisy=0",
                    f"Cp{idx} {lp_node} 0 {_fmt(c_p)}",
                    f"Es{idx}_a {out_node} {mid_node} {prev} 0 {_fmt(ratio_pz)}",
                    f"Es{idx}_b {mid_node} 0 {lp_node} 0 {_fmt(1.0 - ratio_pz)}",
                ]
            )
            prev = out_node
        final_stage = prev
    else:
        stage_lines.extend(
            [
                "Rp1 n_dvdd n_s1 1.0 noisy=0",
                f"Cp1 n_s1 0 {_fmt(c_p)}",
            ]
        )
        final_stage = "n_s1"

    stages_block = "\n".join(stage_lines)
    return f"""* configurable_bgr ngspice AC PSRR (biproper + dropout slope, zero DC double-counting)
{_core_param_block(cfg)}
Vdd vdd 0 dc {_fmt(vdd_op)} ac 1
Vddnom n_vddnom 0 dc {_fmt(cfg.vdd_nom_v)}
Edvdd n_dvdd 0 vdd n_vddnom 1.0
{stages_block}
Btk n_tk 0 V={{ temper + 273.15 }}
Bvbe n_vbe 0 V={{ VG0_V - (VG0_V - VBE0_V)*(V(n_tk)/T0_K) - (ETA - ALPHA)*K_OVER_Q*V(n_tk)*ln(V(n_tk)/T0_K) }}
Br1 n_r1 0 V={{ max(1 + R1_TC*(V(n_tk) - T0_K) + R1_TC2*pow(V(n_tk) - T0_K, 2), 1e-6) }}
Br2 n_r2 0 V={{ max(1 + R2_TC*(V(n_tk) - T0_K) + R2_TC2*pow(V(n_tk) - T0_K, 2), 1e-6) }}
Br3 n_r3 0 V={{ max(1 + R3_TC*(V(n_tk) - T0_K) + R3_TC2*pow(V(n_tk) - T0_K, 2), 1e-6) }}
Bbeta n_beta 0 V={{ BETA_0 > 0 ? BETA_0 * pow(V(n_tk)/T0_K, BETA_XTB) : 1.0 }}
Baf n_af 0 V={{ BETA_0 > 0 ? V(n_beta) / (V(n_beta) + 1.0) : 1.0 }}
Bvib n_vib 0 V={{ BETA_0 > 0 ? (I_BRANCH_A / V(n_beta)) * R_BASE_ERR : 0.0 }}
Bvcurv n_vcurv 0 V={{ CURV_COMP_GAIN * (ETA - ALPHA) * K_OVER_Q * (V(n_tk)*ln(V(n_tk)/T0_K) - (V(n_tk) - T0_K)) }}
Bm n_m 0 V={{ PTAT_MULT * M0 * (V(n_r2) / V(n_r1)) * V(n_af) }}
Bkout n_kout 0 V={{ OUT_SCALE * (V(n_r3) / V(n_r2)) }}
Bvdc_core n_vdc_core 0 V={{ V(n_kout)*K_TRIM*(V(n_vbe) + V(n_m)*K_OVER_Q*V(n_tk)*ln(N_AREA) + (1 + V(n_m))*VOS_V + V(n_vcurv) + V(n_vib)) + LINE_REG*V(n_dvdd) }}
Epsrr n_vdc n_vdc_core {final_stage} n_dvdd {_fmt(k_psrr)}
Bxceil n_xceil 0 V={{ V(vdd) - V_HEADROOM }}
Bvceil n_vceil 0 V={{ 0.5*(V(n_xceil) + abs(V(n_xceil))) + SIG_DO*ln(1 + exp(-abs(V(n_xceil))/SIG_DO)) }}
Bdiff n_diff 0 V={{ V(n_vdc) - V(n_vceil) }}
Bvlim n_int 0 V={{ 0.5*(V(n_vdc) + V(n_vceil) - abs(V(n_diff))) - SIG_DO*ln(1 + exp(-abs(V(n_diff))/SIG_DO)) }}
Rout n_int vref {_fmt(cfg.r_out_ohm)} noisy=0
Rload vref 0 1e12 noisy=0
.options reltol=1e-7 abstol=1e-12 vntol=1e-9
.temp {_fmt(temp_op)}
.control
  set numdgt=12
  ac dec {int(cfg.sweep.points_per_decade)} {_fmt(cfg.sweep.f_start_hz)} {_fmt(cfg.sweep.f_stop_hz)}
  set wr_singlescale
  wrdata {wrdata_name} v(vref)
  quit
.endc
.end
"""


def render_stability_netlist(cfg: BgrConfig, *, wrdata_name: str) -> str:
    """Render a native linear RC + E-source ngspice AC loop-stability deck (Vret/Vinj = -T(s))."""
    a0 = 10.0 ** (cfg.loop_gain_dc_db / 20.0)
    c1 = 1.0 / (2.0 * math.pi * max(cfg.loop_p1_hz, 1.0e-30))
    c2 = 1.0 / (2.0 * math.pi * max(cfg.loop_p2_hz, 1.0e-30))

    lines = [
        "* configurable_bgr ngspice AC open-loop stability (Vret/Vinj = -T(s))",
        "Vinj vinj 0 dc 0 ac 1",
        f"E1 n_s1_in 0 vinj 0 {_fmt(-a0)}",
        "R1 n_s1_in n_s1 1.0 noisy=0",
        f"C1 n_s1 0 {_fmt(c1)}",
    ]

    if cfg.loop_z1_hz > 0.0:
        ratio_pz = cfg.loop_p2_hz / cfg.loop_z1_hz
        lines.extend(
            [
                "R2 n_s1 n_lp2 1.0 noisy=0",
                f"C2 n_lp2 0 {_fmt(c2)}",
                f"E2a n_s2 n_mid2 n_s1 0 {_fmt(ratio_pz)}",
                f"E2b n_mid2 0 n_lp2 0 {_fmt(1.0 - ratio_pz)}",
            ]
        )
    else:
        lines.extend(
            [
                "E2 n_s2_in 0 n_s1 0 1.0",
                "R2 n_s2_in n_s2 1.0 noisy=0",
                f"C2 n_s2 0 {_fmt(c2)}",
            ]
        )

    if cfg.loop_p3_hz > 0.0:
        c3 = 1.0 / (2.0 * math.pi * cfg.loop_p3_hz)
        lines.extend(
            [
                "E3 n_s3_in 0 n_s2 0 1.0",
                "R3 n_s3_in vret 1.0 noisy=0",
                f"C3 vret 0 {_fmt(c3)}",
            ]
        )
    else:
        lines.append("E3 vret 0 n_s2 0 1.0")

    lines.extend(
        [
            "Rload vret 0 1e12 noisy=0",
            f".temp {_fmt(cfg.t0_c)}",
            ".control",
            "  set numdgt=12",
            f"  ac dec {int(cfg.sweep.stability_points_per_decade)} "
            f"{_fmt(cfg.sweep.stability_f_start_hz)} {_fmt(cfg.sweep.stability_f_stop_hz)}",
            "  set wr_singlescale",
            f"  wrdata {wrdata_name} v(vret)",
            "  quit",
            ".endc",
            ".end",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_noise_branch(
    *,
    tag: str,
    en_w: float,
    en_f: float,
    ef: float,
    four_kt: float,
    out_node: str,
) -> list[str]:
    """Emit an orthogonal thermal + flicker ngspice noise branch driving ``out_node``."""
    lines: list[str] = []
    w_node = f"n_{tag}_w"
    f_node = f"n_{tag}_f"

    has_w = en_w > 0.0
    has_f = en_f > 0.0

    if has_w and has_f:
        r_total = (en_w * en_w) / four_kt
        r_flk = min(1.0e-3, 0.01 * r_total)
        r_white = max(r_total - r_flk, 1.0e-12)
        kf_val = (en_f / r_flk) ** 2
        lines.extend(
            [
                f"R{tag}_w {w_node} 0 {_fmt(r_white)}",
                f".model rflk_{tag} r (kf={_fmt(kf_val)} af=2.0 ef={_fmt(ef)})",
                f"Ibias_{tag} 0 {f_node} dc 1.0",
                f"R{tag}_f {f_node} 0 {_fmt(r_flk)} rflk_{tag}",
                f"E{tag}_sum1 {out_node}_1 0 {w_node} 0 1.0",
                f"E{tag}_sum2 {out_node} {out_node}_1 {f_node} 0 1.0",
            ]
        )
    elif has_w:
        r_white = max((en_w * en_w) / four_kt, 1.0e-12)
        lines.extend(
            [
                f"R{tag}_w {w_node} 0 {_fmt(r_white)}",
                f"E{tag}_sum {out_node} 0 {w_node} 0 1.0",
            ]
        )
    elif has_f:
        r_flk = max(min(1.0e-3, 1.0e-12 * (en_f * en_f) / four_kt), 1.0e-15)
        kf_val = (en_f / r_flk) ** 2
        lines.extend(
            [
                f"R{tag}_w {w_node} 0 1.0 noisy=0",
                f".model rflk_{tag} r (kf={_fmt(kf_val)} af=2.0 ef={_fmt(ef)})",
                f"Ibias_{tag} 0 {f_node} dc 1.0",
                f"R{tag}_f {f_node} 0 {_fmt(r_flk)} rflk_{tag}",
                f"E{tag}_sum1 {out_node}_1 0 {w_node} 0 1.0",
                f"E{tag}_sum2 {out_node} {out_node}_1 {f_node} 0 1.0",
            ]
        )
    else:
        lines.extend(
            [
                f"R{tag}_w {w_node} 0 1.0 noisy=0",
                f"E{tag}_sum {out_node} 0 {w_node} 0 1.0",
            ]
        )
    return lines


def render_noise_netlist(
    cfg: BgrConfig,
    *,
    wrdata_name: str,
    temp_c: float | None = None,
) -> str:
    """Render a native ngspice ``.noise`` deck (behavioral or two-path physical)."""
    temp_op = cfg.t0_c if temp_c is None else float(temp_c)
    t_k = temp_op + 273.15
    four_kt = 4.0 * _BOLTZMANN_K * t_k

    if cfg.noise.is_physical:
        bd = resolve_physical_noise(cfg, temp_c=temp_op)
        ef = cfg.noise.en_flicker_ef

        if cfg.noise.enabled:
            loop_lines = _render_noise_branch(
                tag="loop",
                en_w=bd["en_loop_white_v_per_sqrt_hz"],
                en_f=bd["en_loop_flicker_1hz_v_per_sqrt_hz"],
                ef=ef,
                four_kt=four_kt,
                out_node="n_loop_sum",
            )
            dir_lines = _render_noise_branch(
                tag="dir",
                en_w=bd["en_direct_white_v_per_sqrt_hz"],
                en_f=bd["en_direct_flicker_1hz_v_per_sqrt_hz"],
                ef=ef,
                four_kt=four_kt,
                out_node="n_dir_sum",
            )
        else:
            loop_lines = _render_noise_branch(
                tag="loop",
                en_w=0.0,
                en_f=0.0,
                ef=ef,
                four_kt=four_kt,
                out_node="n_loop_sum",
            )
            dir_lines = _render_noise_branch(
                tag="dir",
                en_w=0.0,
                en_f=0.0,
                ef=ef,
                four_kt=four_kt,
                out_node="n_dir_sum",
            )

        c_loop_lp = 1.0 / (2.0 * math.pi * max(bd["loop_bw_hz"], 1.0e-30))
        loop_block = "\n".join(loop_lines)
        dir_block = "\n".join(dir_lines)

        lp_block = ""
        src_node = "n_sum"
        if cfg.noise.en_lp_pole_hz > 0.0:
            c_lp = 1.0 / (2.0 * math.pi * cfg.noise.en_lp_pole_hz)
            lp_block = f"Rlp n_sum n_lp 1.0 noisy=0\nClp n_lp 0 {_fmt(c_lp)}\n"
            src_node = "n_lp"

        return f"""* configurable_bgr ngspice native two-path physical output noise bench
Vin n_in 0 dc 0 ac 1
Rin n_in 0 1e6 noisy=0
* Loop-bandwidth-filtered noise path (op-amp, R1, Q1/Q2, mirror)
{loop_block}
Rloop_lp n_loop_sum n_loop_lp 1.0 noisy=0
Cloop_lp n_loop_lp 0 {_fmt(c_loop_lp)}
* Direct unfiltered noise path (R2/R3out, Q3)
{dir_block}
* Orthogonal summation of loop and direct paths
Esum1 n_sum1 0 n_loop_lp 0 1.0
Esum2 n_sum n_sum1 n_dir_sum 0 1.0
{lp_block}Eout n_int 0 {src_node} 0 1.0
Rout n_int vref {_fmt(cfg.r_out_ohm)} noisy=0
Rload vref 0 1e12 noisy=0
.temp {_fmt(temp_op)}
.control
  set numdgt=12
  noise v(vref) Vin dec {int(cfg.sweep.points_per_decade)} {_fmt(cfg.sweep.f_start_hz)} {_fmt(cfg.sweep.f_stop_hz)}
  setplot noise1
  set wr_singlescale
  wrdata {wrdata_name} onoise_spectrum
  quit
.endc
.end
"""

    r_flk = 1.0e-3
    if cfg.noise.enabled:
        en_w = cfg.noise.en_white_v_per_sqrt_hz
        en_f = cfg.noise.en_flicker_1hz_v_per_sqrt_hz
        r_white = max((en_w * en_w) / four_kt - (r_flk if en_f > 0.0 else 0.0), 1.0e-12)
        kf_val = (en_f / r_flk) ** 2 if en_f > 0.0 else 0.0
    else:
        r_white = 1.0e-12
        kf_val = 0.0

    lp_block = ""
    src_node = "n_sum"
    if cfg.noise.en_lp_pole_hz > 0.0:
        c_lp = 1.0 / (2.0 * math.pi * cfg.noise.en_lp_pole_hz)
        lp_block = f"Rlp n_sum n_lp 1.0 noisy=0\nClp n_lp 0 {_fmt(c_lp)}\n"
        src_node = "n_lp"

    flk_block = (
        f".model rflk r (kf={_fmt(kf_val)} af=2.0 ef={_fmt(cfg.noise.en_flicker_ef)})\n"
        f"Ibias 0 n_flk dc 1.0\n"
        f"Rflk n_flk 0 {_fmt(r_flk)} rflk\n"
        if kf_val > 0.0
        else "Rflk n_flk 0 1.0 noisy=0\n"
    )
    rw_line = (
        f"Rwhite n_w 0 {_fmt(r_white)}\n"
        if (cfg.noise.enabled and cfg.noise.en_white_v_per_sqrt_hz > 0.0)
        else "Rwhite n_w 0 1.0 noisy=0\n"
    )

    return f"""* configurable_bgr ngspice native output noise bench
Vin n_in 0 dc 0 ac 1
Rin n_in 0 1e6 noisy=0
{rw_line}{flk_block}Esum1 n_sum1 0 n_w 0 1.0
Esum2 n_sum n_sum1 n_flk 0 1.0
{lp_block}Eout n_int 0 {src_node} 0 1.0
Rout n_int vref {_fmt(cfg.r_out_ohm)} noisy=0
Rload vref 0 1e12 noisy=0
.temp {_fmt(temp_op)}
.control
  set numdgt=12
  noise v(vref) Vin dec {int(cfg.sweep.points_per_decade)} {_fmt(cfg.sweep.f_start_hz)} {_fmt(cfg.sweep.f_stop_hz)}
  setplot noise1
  set wr_singlescale
  wrdata {wrdata_name} onoise_spectrum
  quit
.endc
.end
"""


def render_startup_netlist(cfg: BgrConfig, *, wrdata_name: str) -> str:
    """Render a native ngspice POR-gated transient startup deck."""
    t_stop = cfg.sweep.startup_duration_s
    t_step = t_stop / max(cfg.sweep.startup_points - 1, 1)
    t_rel = cfg.sweep.por_release_s
    t_rel_end = t_rel + cfg.sweep.por_fall_s
    return f"""* configurable_bgr ngspice POR-gated startup transient
{_core_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Ven en 0 dc {_fmt(cfg.vdd_nom_v)}
Vpor por 0 PWL(0 {_fmt(cfg.vdd_nom_v)} {_fmt(t_rel)} {_fmt(cfg.vdd_nom_v)} {_fmt(t_rel_end)} 0)
{_dc_core_subcircuit_lines()}
Benact n_en_act 0 V={{ 0.5*(1 + tanh((V(en) - 0.5)/0.02)) * 0.5*(1 + tanh((0.5 - V(por))/0.02)) }}
Rstart n_en_act n_start 1.0 noisy=0
Cstart n_start 0 {{TAU_START}}
Bvint n_int 0 V={{ V(n_vlim)*min(1.0, max(0.0, V(n_start))) + V_INIT*(1 - min(1.0, max(0.0, V(n_start)))) }}
Rout n_int vref {{R_OUT}} noisy=0
Rload vref 0 1e12 noisy=0
.options reltol=1e-7 abstol=1e-15 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  set numdgt=12
  tran {_fmt(t_step)} {_fmt(t_stop)}
  set wr_singlescale
  wrdata {wrdata_name} v(vref)
  quit
.endc
.end
"""


def render_deadlock_escape_netlist(
    cfg: BgrConfig,
    *,
    wrdata_name: str,
    t_por_release_s: float,
    t_brownout_start_s: float,
    t_brownout_end_s: float,
    t_stop_s: float,
) -> str:
    """Render a native ngspice POR deadlock-hold, escape, brownout reset, and re-escape deck."""
    t_fall = cfg.sweep.por_fall_s
    t_step = t_stop_s / 1800.0
    vdd = _fmt(cfg.vdd_nom_v)
    por_pwl = (
        f"PWL(0 {vdd} {_fmt(t_por_release_s)} {vdd} {_fmt(t_por_release_s + t_fall)} 0 "
        f"{_fmt(t_brownout_start_s)} 0 {_fmt(t_brownout_start_s + t_fall)} {vdd} "
        f"{_fmt(t_brownout_end_s)} {vdd} {_fmt(t_brownout_end_s + t_fall)} 0)"
    )
    return f"""* configurable_bgr ngspice POR deadlock escape & brownout recovery
{_core_param_block(cfg)}
Vdd vdd 0 dc {vdd}
Ven en 0 dc {vdd}
Vpor por 0 {por_pwl}
{_dc_core_subcircuit_lines()}
Benact n_en_act 0 V={{ 0.5*(1 + tanh((V(en) - 0.5)/0.02)) * 0.5*(1 + tanh((0.5 - V(por))/0.02)) }}
Rstart n_en_act n_start 1.0 noisy=0
Cstart n_start 0 {{TAU_START}}
Bidd vdd 0 I={{ (min(1.0, max(0.0, V(n_start))) * max(0.0, IQ_A + IQ_TC*(V(n_tk) - T0_K)) + (1 - min(1.0, max(0.0, V(n_start)))) * max(0.0, IQ_OFF_A)) * min(1.0, max(0.0, V(vdd) / max(VDD_NOM*0.5, 0.1))) }}
Bvint n_int 0 V={{ V(n_vlim)*min(1.0, max(0.0, V(n_start))) + V_INIT*(1 - min(1.0, max(0.0, V(n_start)))) }}
Rout n_int vref {{R_OUT}} noisy=0
Rload vref 0 1e12 noisy=0
.options reltol=1e-7 abstol=1e-15 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  set numdgt=12
  tran {_fmt(t_step)} {_fmt(t_stop_s)}
  let idd = -i(Vdd)
  set wr_singlescale
  wrdata {wrdata_name} v(vref) idd
  quit
.endc
.end
"""


def _render_mismatch_op_netlist(
    cfg: BgrConfig,
    draws: list[MismatchDraw],
    trim_codes: list[int],
    *,
    out_txt_name: str,
) -> str:
    """Render a parallel-bank ngspice DC operating-point deck for Monte Carlo mismatch."""
    lines = [
        "* configurable_bgr ngspice parallel-bank Monte Carlo mismatch operating point",
        f".param T0_K={_fmt(cfg.t0_k)}",
        f".param K_OVER_Q={_fmt(K_OVER_Q)}",
        f".param VG0_V={_fmt(cfg.vg0_v)}",
        f".param VBE0_V={_fmt(cfg.vbe0_v)}",
        f".param ETA={_fmt(cfg.eta)}",
        f".param ALPHA={_fmt(cfg.alpha)}",
        f".param PTAT_MULT={_fmt(cfg.ptat_gain_mult)}",
        f".param R1_TC={_fmt(cfg.r1_tc_ppm_per_k * 1.0e-6)}",
        f".param R2_TC={_fmt(cfg.r2_tc_ppm_per_k * 1.0e-6)}",
        f".param R3_TC={_fmt(cfg.r3_tc_ppm_per_k * 1.0e-6)}",
        f".param R1_TC2={_fmt(cfg.r1_tc2_ppm_per_k2 * 1.0e-6)}",
        f".param R2_TC2={_fmt(cfg.r2_tc2_ppm_per_k2 * 1.0e-6)}",
        f".param R3_TC2={_fmt(cfg.r3_tc2_ppm_per_k2 * 1.0e-6)}",
        f".param CURV_COMP_GAIN={_fmt(cfg.curv_comp_gain)}",
        f".param BETA_0={_fmt(cfg.beta_0)}",
        f".param BETA_XTB={_fmt(cfg.beta_xtb)}",
        f".param I_BRANCH_A={_fmt(cfg.i_branch_a)}",
        f".param R_BASE_ERR={_fmt(cfg.r_base_err_ohm)}",
        f".param VDD_NOM={_fmt(cfg.vdd_nom_v)}",
        f".param LINE_REG={_fmt(cfg.effective_line_reg_v_per_v)}",
        f".param V_HEADROOM={_fmt(cfg.v_headroom_v)}",
        f".param SIG_DO={_fmt(max(cfg.v_dropout_smooth_v, 1.0e-4))}",
        f".param R_OUT={_fmt(cfg.r_out_ohm)}",
        f"Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}",
        "Btk n_tk 0 V={ temper + 273.15 }",
        "Bvbe n_vbe 0 V={ VG0_V - (VG0_V - VBE0_V)*(V(n_tk)/T0_K) - (ETA - ALPHA)*K_OVER_Q*V(n_tk)*ln(V(n_tk)/T0_K) }",
        "Br1 n_r1 0 V={ 1 + R1_TC*(V(n_tk) - T0_K) + R1_TC2*pow(V(n_tk) - T0_K, 2) }",
        "Br2 n_r2 0 V={ 1 + R2_TC*(V(n_tk) - T0_K) + R2_TC2*pow(V(n_tk) - T0_K, 2) }",
        "Br3 n_r3 0 V={ 1 + R3_TC*(V(n_tk) - T0_K) + R3_TC2*pow(V(n_tk) - T0_K, 2) }",
        "Bbeta n_beta 0 V={ BETA_0 > 0 ? BETA_0 * pow(V(n_tk)/T0_K, BETA_XTB) : 1.0 }",
        "Baf n_af 0 V={ BETA_0 > 0 ? V(n_beta) / (V(n_beta) + 1.0) : 1.0 }",
        "Bvib n_vib 0 V={ BETA_0 > 0 ? (I_BRANCH_A / V(n_beta)) * R_BASE_ERR : 0.0 }",
        "Bvcurv n_vcurv 0 V={ CURV_COMP_GAIN * (ETA - ALPHA) * K_OVER_Q * (V(n_tk)*ln(V(n_tk)/T0_K) - (V(n_tk) - T0_K)) }",
        "Bxceil n_xceil 0 V={ V(vdd) - V_HEADROOM }",
        "Bvceil n_vceil 0 V={ 0.5*(V(n_xceil) + abs(V(n_xceil))) + SIG_DO*ln(1 + exp(-abs(V(n_xceil))/SIG_DO)) }",
    ]

    def _emit_instance(tag: str, n_area: float, m0: float, out_scale: float, vos: float, k_trim: float) -> None:
        lines.extend(
            [
                f"Bm_{tag} n_m_{tag} 0 V={{ PTAT_MULT * {_fmt(m0)} * (V(n_r2) / V(n_r1)) * V(n_af) }}",
                f"Bk_{tag} n_k_{tag} 0 V={{ {_fmt(out_scale)} * (V(n_r3) / V(n_r2)) }}",
                f"Bvdc_{tag} n_vdc_{tag} 0 V={{ V(n_k_{tag})*{_fmt(k_trim)}*(V(n_vbe) + V(n_m_{tag})*K_OVER_Q*V(n_tk)*ln({_fmt(n_area)}) + (1 + V(n_m_{tag}))*({_fmt(vos)}) + V(n_vcurv) + V(n_vib)) + LINE_REG*(V(vdd) - VDD_NOM) }}",
                f"Bdiff_{tag} n_diff_{tag} 0 V={{ V(n_vdc_{tag}) - V(n_vceil) }}",
                f"Bvlim_{tag} n_int_{tag} 0 V={{ 0.5*(V(n_vdc_{tag}) + V(n_vceil) - abs(V(n_diff_{tag}))) - SIG_DO*ln(1 + exp(-abs(V(n_diff_{tag}))/SIG_DO)) }}",
                f"Rout_{tag} n_int_{tag} vref_{tag} {{R_OUT}} noisy=0",
                f"Rld_{tag} vref_{tag} 0 1e12 noisy=0",
            ]
        )

    center_cfg = replace(cfg, trim_code=cfg.trim_center_code)
    _emit_instance(
        "nom",
        center_cfg.n_area_ratio,
        center_cfg.effective_r2_over_r1,
        center_cfg.out_scale,
        center_cfg.vos_v,
        center_cfg.trim_factor,
    )
    for draw, code in zip(draws, trim_codes, strict=True):
        k_trim = replace(cfg, trim_code=int(code)).trim_factor
        _emit_instance(
            f"s{draw.sample_idx}",
            draw.n_area_ratio,
            draw.r2_over_r1,
            draw.out_scale,
            draw.vos_v,
            k_trim,
        )

    lines.extend(
        [
            ".options reltol=1e-7 abstol=1e-12 vntol=1e-9",
            f".temp {_fmt(cfg.t0_c)}",
            ".control",
            "  set numdgt=12",
            "  op",
            f"  print v(vref_nom) > {out_txt_name}",
        ]
    )
    for draw in draws:
        lines.append(f"  print v(vref_s{draw.sample_idx}) >> {out_txt_name}")
    lines.extend(["  quit", ".endc", ".end"])
    return "\n".join(lines) + "\n"


def _parse_kv_voltages(path: Path) -> dict[str, float]:
    """Parse ``v(vref_<tag>) = <voltage>`` (or ``<tag> <voltage>``) ngspice ``op`` output."""
    if not path.is_file():
        raise FileNotFoundError(f"ngspice mismatch output missing: {path}")
    values: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        if "=" in text:
            lhs, rhs = text.split("=", 1)
            key = lhs.strip().lower()
            if key.startswith("v(vref_") and key.endswith(")"):
                key = key[len("v(vref_") : -1]
            values[key] = float(rhs.strip())
            continue
        parts = text.split()
        if len(parts) == 2:
            values[parts[0]] = float(parts[1])
    if not values:
        raise ValueError(f"no node voltages parsed from {path}")
    return values


def run_ngspice_netlist(
    netlist: str,
    *,
    work_dir: Path,
    stem: str,
    wrdata_name: str,
    timeout_s: float = 60.0,
) -> tuple[Path, Path]:
    """Execute ngspice in batch mode and verify output file exists."""
    work_dir.mkdir(parents=True, exist_ok=True)
    netlist_path = work_dir / f"{stem}.cir"
    log_path = work_dir / f"{stem}.log"
    wrdata_path = work_dir / wrdata_name
    if wrdata_path.exists():
        wrdata_path.unlink()
    netlist_path.write_text(netlist, encoding="utf-8")
    exe = find_ngspice_executable()
    completed = subprocess.run(
        [exe, "-b", netlist_path.name],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"ngspice exited with code {completed.returncode}; see {log_path}")
    if not wrdata_path.is_file():
        raise FileNotFoundError(f"ngspice did not produce {wrdata_path}; see {log_path}")
    return wrdata_path, log_path


def simulate_temp_sweep_ngspice(cfg: BgrConfig, output_dir: Path) -> TempSweepResult:
    """Run native ngspice DC temperature sweep and parse ``temp_sweep.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "temp_sweep.wrdata"
    netlist = render_dc_netlist(cfg, sweep_kind="temp", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="temp_sweep", wrdata_name=wrdata_name
    )
    temp_c, vref_v = read_ngspice_wrdata_real(wrdata_path)
    return build_temp_sweep_result(cfg, temp_c, vref_v, source="ngspice")


def simulate_line_reg_ngspice(cfg: BgrConfig, output_dir: Path) -> LineRegResult:
    """Run native ngspice DC line regulation sweep and parse ``line_reg.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "line_reg.wrdata"
    netlist = render_dc_netlist(cfg, sweep_kind="line", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="line_reg", wrdata_name=wrdata_name
    )
    vdd_v, vref_v = read_ngspice_wrdata_real(wrdata_path)
    return build_line_reg_result(cfg, vdd_v, vref_v, source="ngspice")


def simulate_load_reg_ngspice(cfg: BgrConfig, output_dir: Path) -> LoadRegResult:
    """Run native ngspice DC load regulation sweep and parse ``load_reg.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "load_reg.wrdata"
    netlist = render_dc_netlist(cfg, sweep_kind="load", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="load_reg", wrdata_name=wrdata_name
    )
    iload_a, vref_v = read_ngspice_wrdata_real(wrdata_path)
    return build_load_reg_result(cfg, iload_a, vref_v, source="ngspice")


def simulate_dropout_ngspice(cfg: BgrConfig, output_dir: Path) -> DropoutResult:
    """Run native ngspice DC smooth dropout sweep and parse ``dropout_sweep.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "dropout_sweep.wrdata"
    netlist = render_dc_netlist(cfg, sweep_kind="dropout", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="dropout_sweep", wrdata_name=wrdata_name
    )
    vdd_v, vref_v = read_ngspice_wrdata_real(wrdata_path)
    return build_dropout_result(cfg, vdd_v, vref_v, source="ngspice")


def simulate_psrr_ngspice(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
) -> PsrrSimulationResult:
    """Run native ngspice AC PSRR sweep and parse ``psrr.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "psrr.wrdata"
    netlist = render_psrr_netlist(cfg, wrdata_name=wrdata_name, vdd_v=vdd_v, temp_c=temp_c)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="psrr", wrdata_name=wrdata_name
    )
    freq_hz, vref_ac = read_ngspice_wrdata_complex(wrdata_path)
    return build_psrr_result(freq_hz, psrr_db_from_transfer(vref_ac), source="ngspice")


def simulate_noise_ngspice(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    temp_c: float | None = None,
) -> NoiseSimulationResult:
    """Run native ngspice ``.noise`` analysis and parse ``noise.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "noise.wrdata"
    netlist = render_noise_netlist(cfg, wrdata_name=wrdata_name, temp_c=temp_c)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="noise", wrdata_name=wrdata_name
    )
    freq_hz, en = read_ngspice_wrdata_real(wrdata_path)
    if not cfg.noise.enabled:
        en = np.zeros_like(en)
    lp_pole = cfg.noise.en_lp_pole_hz if cfg.noise.en_lp_pole_hz > 0.0 else None
    if cfg.noise.is_physical:
        temp_op = cfg.t0_c if temp_c is None else float(temp_c)
        bd = resolve_physical_noise(cfg, temp_c=temp_op)
        return build_noise_result(
            freq_hz,
            en,
            source="ngspice",
            has_hf_rolloff=True,
            breakdown=bd,
            hf_pole_hz=lp_pole,
        )
    return build_noise_result(
        freq_hz,
        en,
        source="ngspice",
        has_hf_rolloff=cfg.noise.en_lp_pole_hz > 0.0,
        hf_pole_hz=lp_pole,
    )


def simulate_startup_ngspice(cfg: BgrConfig, output_dir: Path) -> StartupResult:
    """Run native ngspice POR-gated transient startup and parse ``startup.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "startup.wrdata"
    netlist = render_startup_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="startup", wrdata_name=wrdata_name
    )
    time_s, vref_v = read_ngspice_wrdata_real(wrdata_path)
    return build_startup_result(cfg, time_s, vref_v, source="ngspice")


def simulate_por_deadlock_escape_ngspice(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    t_por_release_s: float | None = None,
    t_brownout_start_s: float = 380.0e-6,
    t_brownout_end_s: float = 520.0e-6,
    t_stop_s: float = 900.0e-6,
) -> DeadlockEscapeResult:
    """Run native ngspice POR deadlock-escape and brownout recovery transient."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "deadlock_escape.wrdata"
    t_rel = cfg.sweep.por_release_s if t_por_release_s is None else float(t_por_release_s)
    netlist = render_deadlock_escape_netlist(
        cfg,
        wrdata_name=wrdata_name,
        t_por_release_s=t_rel,
        t_brownout_start_s=t_brownout_start_s,
        t_brownout_end_s=t_brownout_end_s,
        t_stop_s=t_stop_s,
    )
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="deadlock_escape", wrdata_name=wrdata_name
    )
    time_s, (vref_v, idd_a) = read_ngspice_wrdata_multi(wrdata_path, num_signals=2)
    return build_deadlock_escape_result(
        cfg,
        time_s,
        vref_v,
        idd_a,
        t_por_release_s=t_rel,
        t_brownout_start_s=t_brownout_start_s,
        t_brownout_end_s=t_brownout_end_s,
        source="ngspice",
    )


def simulate_trim_sweep_ngspice(cfg: BgrConfig, output_dir: Path) -> TrimSweepResult:
    """Run native ngspice 7-bit R3out trim DC sweep and parse ``trim_sweep.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "trim_sweep.wrdata"
    netlist = render_trim_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="trim_sweep", wrdata_name=wrdata_name
    )
    codes, vref_v = read_ngspice_wrdata_real(wrdata_path)
    return build_trim_result(cfg, codes, vref_v, source="ngspice")


def simulate_stability_ngspice(cfg: BgrConfig, output_dir: Path) -> StabilityResult:
    """Run native ngspice AC open-loop stability sweep and parse ``stability.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "stability.wrdata"
    netlist = render_stability_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="stability", wrdata_name=wrdata_name
    )
    freq_hz, vret_ac = read_ngspice_wrdata_complex(wrdata_path)
    return build_stability_result(freq_hz, return_ratio_from_measured(vret_ac), source="ngspice")


def render_ibias_netlist(cfg: BgrConfig, *, wrdata_name: str) -> str:
    """Render a native ngspice DC temperature sweep deck measuring ``Vref(T)`` and ``IBIAS(T)``."""
    start = cfg.sweep.temp_start_c
    stop = cfg.sweep.temp_stop_c
    step = (stop - start) / max(cfg.sweep.temp_points - 1, 1)
    dc_cmd = f"dc temp {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    return f"""* configurable_bgr_ibias ngspice DC temperature sweep (Vref + IBIAS)
{_core_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Ven en 0 dc {_fmt(cfg.vdd_nom_v)}
Vpor por 0 dc 0
{_dc_core_subcircuit_lines()}
Benact n_en 0 V={{ 0.5*(1 + tanh((V(en) - 0.5)/0.02)) * 0.5*(1 + tanh((0.5 - V(por))/0.02)) }}
Bvint n_int 0 V={{ V(n_vlim)*V(n_en) + V_INIT*(1 - V(n_en)) }}
Rout n_int vref {{R_OUT}} noisy=0
Rload vref 0 1e12 noisy=0
Vibias ibias 0 dc 0
Biptat n_iptat 0 V={{ I_BRANCH_A * (V(n_tk)/T0_K) / V(n_r1) }}
Bictat n_ictat 0 V={{ I_BRANCH_A * (V(n_vbe)/VBE0_V) / V(n_r2) }}
Bibias ibias 0 I={{ max(0.0, IBIAS_PTAT_FRAC*V(n_iptat) + (1 - IBIAS_PTAT_FRAC)*V(n_ictat)) * V(n_en) * min(1.0, max(0.0, V(vdd) / max(VDD_NOM*0.5, 0.1))) }}
.options reltol=1e-7 abstol=1e-15 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  set numdgt=12
  {dc_cmd}
  let ibias_meas = -i(Vibias)
  set wr_singlescale
  wrdata {wrdata_name} v(vref) ibias_meas
  quit
.endc
.end
"""


def simulate_ibias_sweep_ngspice(cfg: BgrConfig, output_dir: Path) -> IbiasSweepResult:
    """Run native ngspice DC temperature sweep for ``Vref(T)`` and ``IBIAS(T)``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "ibias_sweep.wrdata"
    netlist = render_ibias_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="ibias_sweep", wrdata_name=wrdata_name
    )
    temp_c, (vref_v, ibias_a) = read_ngspice_wrdata_multi(wrdata_path, num_signals=2)
    return build_ibias_sweep_result(cfg, temp_c, ibias_a, vref_v, source="ngspice")


def simulate_mismatch_ngspice(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    n_samples: int | None = None,
    seed: int | None = None,
) -> MismatchResult:
    """Run 2-pass native ngspice Monte Carlo mismatch (untrimmed op -> 7-bit trim -> trimmed op)."""
    work_dir = output_dir / "logs" / "ngspice"
    rng_seed = cfg.sweep.mismatch_seed if seed is None else int(seed)
    draws = generate_mismatch_draws(cfg, n_samples=n_samples, seed=rng_seed)
    center_code = cfg.trim_center_code

    # Pass 1: untrimmed DC operating point across all N_mc draws + nominal target
    net_u = _render_mismatch_op_netlist(
        cfg, draws, [center_code] * len(draws), out_txt_name="mismatch_untrimmed.txt"
    )
    txt_u, _ = run_ngspice_netlist(
        net_u, work_dir=work_dir, stem="mismatch_untrimmed", wrdata_name="mismatch_untrimmed.txt"
    )
    vals_u = _parse_kv_voltages(txt_u)
    v_target = vals_u["nom"]
    v_untrimmed = np.array([vals_u[f"s{d.sample_idx}"] for d in draws], dtype=np.float64)

    # Select optimal integer 7-bit trim codes directly from ngspice untrimmed measurements
    opt_codes = [select_optimal_trim_code(cfg, float(vu), v_target) for vu in v_untrimmed]

    # Pass 2: trimmed DC operating point with locked per-sample integer codes
    net_t = _render_mismatch_op_netlist(
        cfg, draws, opt_codes, out_txt_name="mismatch_trimmed.txt"
    )
    txt_t, _ = run_ngspice_netlist(
        net_t, work_dir=work_dir, stem="mismatch_trimmed", wrdata_name="mismatch_trimmed.txt"
    )
    vals_t = _parse_kv_voltages(txt_t)
    v_trimmed = np.array([vals_t[f"s{d.sample_idx}"] for d in draws], dtype=np.float64)

    return build_mismatch_result(
        cfg,
        draws,
        v_untrimmed,
        np.asarray(opt_codes, dtype=np.float64),
        v_trimmed,
        vref_target_v=v_target,
        seed=rng_seed,
        source="ngspice",
    )
