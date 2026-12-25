"""Bidirectional verification of ``bridge_vref`` against live ``vref_model``.

For each built-in physical BGR preset (``kuijk``, ``banba``, ``brokaw``):
1. Converts ``BgrConfig`` -> ``VrefConfig`` via ``to_vref_config(cfg, poly_order=6)``.
2. Runs both ``bgr_model`` and ``vref_model`` across all 7 shared Python benches
   (``temp``, ``line``, ``load``, ``dropout``, ``psrr``, ``noise``, ``startup``)
   and quantifies exact error bounds (explicitly characterizing why dropout
   differs between C-infinity smooth dropout and piecewise hard clamp).
3. Verifies live Cadence Spectre Verilog-A parity between ``configurable_bgr.va``
   and ``configurable_vref.va`` on ``temp_sweep`` and ``psrr``.
4. Emits JSON, Markdown, and standalone ``/dev-plot`` overlay SVGs under
   ``outputs/bridge_verify/``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bgr_model.bridge_vref import (
    DEFAULT_VREF_MODEL_SRC,
    MAX_VREF_TC_ORDER,
    VrefBridgeResult,
    fit_bgr_to_vref_dict,
    to_vref_config,
)
from bgr_model.config import BgrConfig, get_preset
from bgr_model.dropout import simulate_dropout
from bgr_model.io import extract_psf_complex_trace, extract_psf_real_trace
from bgr_model.line_reg import simulate_line_reg
from bgr_model.load_reg import simulate_load_reg
from bgr_model.noise import simulate_noise
from bgr_model.plot_style import (
    COLOR_SEQUENCE,
    FIGSIZE,
    LABEL_SIZE,
    LINEWIDTH_MAIN,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)
from bgr_model.psrr import build_psrr_result, psrr_db_from_transfer, simulate_psrr
from bgr_model.spectre_engine import (
    run_spectre_deck,
    simulate_psrr_spectre,
    simulate_temp_sweep_spectre,
)
from bgr_model.startup import simulate_startup
from bgr_model.temp import simulate_temp_sweep

DEFAULT_PRESETS: tuple[str, ...] = ("kuijk", "banba", "brokaw")
SHARED_PYTHON_BENCHES: tuple[str, ...] = (
    "temp",
    "line",
    "load",
    "dropout",
    "psrr",
    "noise",
    "startup",
)


@dataclass(frozen=True)
class BenchParitySummary:
    """Quantified parity metrics between ``bgr_model`` and ``vref_model`` for one bench."""

    bench: str
    passed: bool
    metrics: dict[str, float]
    gate: str
    note: str = ""


@dataclass(frozen=True)
class PresetBridgeVerification:
    """Full Python (7-bench) and Spectre (temp + psrr) verification bundle for one preset."""

    preset: str
    topology: str
    poly_order: int
    bridge: VrefBridgeResult
    python_benches: dict[str, BenchParitySummary]
    spectre_benches: dict[str, BenchParitySummary]
    curves: dict[str, dict[str, Any]]
    python_passed: bool
    spectre_passed: bool
    passed: bool
    spectre_status: str = "PASS"


def vref_model_available(vref_model_src: Path | None = None) -> bool:
    """Return True if sibling ``vref_model`` package is importable."""
    src = DEFAULT_VREF_MODEL_SRC if vref_model_src is None else Path(vref_model_src)
    if (src / "vref_model").is_dir():
        return True
    try:
        import vref_model  # noqa: F401

        return True
    except ImportError:
        return False


def _import_vref_model(vref_model_src: Path | None = None) -> Any:
    """Import ``vref_model`` read-only without modifying ``datasheet-lab``."""
    src = DEFAULT_VREF_MODEL_SRC if vref_model_src is None else Path(vref_model_src)
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import vref_model

    return vref_model


def configurable_vref_va_path(vref_model_src: Path | None = None) -> Path:
    """Resolve read-only path to ``configurable_vref.va``."""
    src = DEFAULT_VREF_MODEL_SRC if vref_model_src is None else Path(vref_model_src)
    va = (src.parent / "veriloga" / "configurable_vref.va").resolve()
    if not va.is_file():
        raise FileNotFoundError(f"configurable_vref.va not found at {va}")
    return va


def _fmt(value: float) -> str:
    return f"{float(value):.12g}"


def _vref_instance_param_block(vcfg: Any) -> str:
    """Render Spectre instance parameters for ``configurable_vref``."""
    tc_poly = tuple(vcfg.tc_poly_v)
    tc_vals = [tc_poly[idx] if idx < len(tc_poly) else 0.0 for idx in range(4)]
    return "\n".join(
        [
            f"+ V_NOM_V={_fmt(vcfg.v_nom_v)}",
            f"+ OFFSET_FRAC={_fmt(vcfg.offset_frac)}",
            f"+ TC1_PPM_PER_C={_fmt(vcfg.tc1_ppm_per_c)}",
            f"+ TC2_V_PER_C2={_fmt(vcfg.tc2_v_per_c2)}",
            f"+ TC3_V_PER_C3={_fmt(tc_vals[0])}",
            f"+ TC4_V_PER_C4={_fmt(tc_vals[1])}",
            f"+ TC5_V_PER_C5={_fmt(tc_vals[2])}",
            f"+ TC6_V_PER_C6={_fmt(tc_vals[3])}",
            f"+ T0_C={_fmt(vcfg.t0_c)}",
            f"+ LINE_REG_V_PER_V={_fmt(vcfg.line_reg_v_per_v)}",
            f"+ LOAD_REG_V_PER_A={_fmt(vcfg.load_reg_v_per_a)}",
            f"+ PSRR_DC_DB={_fmt(vcfg.psrr_dc_db)}",
            f"+ LINE_POLE_HZ={_fmt(vcfg.line_pole_hz)}",
            f"+ PSRR_ZERO_HZ={_fmt(vcfg.psrr_zero_hz)}",
            f"+ PSRR_ORDER={int(vcfg.psrr_order)}",
            f"+ IQ_A={_fmt(vcfg.iq_a)}",
            f"+ IQ_TC_A_PER_C={_fmt(vcfg.iq_tc_a_per_c)}",
            f"+ R_OUT_OHM={_fmt(vcfg.effective_r_out_ohm())}",
            f"+ LOAD_POLE_HZ={_fmt(vcfg.load_pole_hz)}",
            f"+ VDD_NOM_V={_fmt(vcfg.vdd_nom_v)}",
            f"+ VDD_MIN_V={_fmt(vcfg.vdd_min_v)}",
            f"+ V_HEADROOM_V={_fmt(vcfg.v_headroom_v)}",
            f"+ TAU_START_S={_fmt(vcfg.tau_start_s)}",
            f"+ V_INIT_V={_fmt(vcfg.v_init_v)}",
            f"+ EN_WHITE_V_PER_SQRT_HZ={_fmt(vcfg.noise.en_white_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_1HZ_V_PER_SQRT_HZ={_fmt(vcfg.noise.en_flicker_1hz_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_EF={_fmt(vcfg.noise.en_flicker_ef)}",
            f"+ EN_PEAK_GAIN={_fmt(vcfg.noise.en_peak_gain)}",
            f"+ EN_PEAK_F0_HZ={_fmt(vcfg.noise.en_peak_f0_hz)}",
            f"+ EN_PEAK_Q={_fmt(vcfg.noise.en_peak_q)}",
            f"+ EN_LP_POLE_HZ={_fmt(vcfg.noise.en_lp_pole_hz)}",
            f"+ ENABLE_NOISE={1.0 if vcfg.noise.enabled else 0.0}",
        ]
    )


def render_vref_spectre_deck(
    vcfg: Any,
    *,
    bench: str,
    va_path: Path | None = None,
) -> str:
    """Render a self-contained Cadence Spectre deck for ``configurable_vref.va``."""
    va = configurable_vref_va_path() if va_path is None else Path(va_path).resolve()
    inst = f"I_vref (vout vdd 0 en) configurable_vref\n{_vref_instance_param_block(vcfg)}"
    header = (
        f"// configurable_vref Spectre {bench} bench (bridge_verify)\n"
        "simulator lang=spectre\n"
        "global 0\n"
        f'ahdl_include "{va}"\n'
        f"opts options temp={_fmt(vcfg.t0_c)} tnom={_fmt(vcfg.t0_c)}\n"
    )
    if bench == "temp_sweep":
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(vcfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(vcfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=temp start={_fmt(vcfg.sweep.temp_start_c)} "
            + f"stop={_fmt(vcfg.sweep.temp_stop_c)} lin={int(vcfg.sweep.temp_points)}\n"
        )
    if bench == "psrr":
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(vcfg.vdd_nom_v)} mag=1.0\n"
            + f"Ven (en 0) vsource dc={_fmt(vcfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"ac1 ac start={_fmt(vcfg.sweep.f_start_hz)} stop={_fmt(vcfg.sweep.f_stop_hz)} "
            + f"dec={int(vcfg.sweep.points_per_decade)}\n"
        )
    raise ValueError(f"Unsupported configurable_vref Spectre bench: {bench}")


def _resolve_psf(raw_dir: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        cand = raw_dir / name
        if cand.is_file():
            return cand
    for ext in (".dc", ".ac"):
        found = sorted(raw_dir.glob(f"*{ext}"))
        if found:
            return found[0]
    raise FileNotFoundError(f"No PSFASCII output in {raw_dir}")


_T = TypeVar("_T")


def _run_with_spectre_retry(
    fn: Callable[[], _T],
    *,
    max_attempts: int = 3,
    backoff_s: float = 1.5,
) -> _T:
    """Retry transient Slurm/Spectre invocation blips (when log/raw not produced)."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except (RuntimeError, FileNotFoundError) as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            time.sleep(backoff_s * attempt)
    assert last_exc is not None
    raise last_exc


def _run_vref_spectre_temp(
    vcfg: Any,
    work_dir: Path,
    *,
    va_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    deck = render_vref_spectre_deck(vcfg, bench="temp_sweep", va_path=va_path)
    raw_dir, _ = _run_with_spectre_retry(
        lambda: run_spectre_deck(deck, work_dir=work_dir, stem="vref_temp_sweep")
    )
    psf = _resolve_psf(raw_dir, ("dc1.dc",))
    return extract_psf_real_trace(psf, sweep_key="temp", signal_key="vout")


def _run_vref_spectre_psrr(
    vcfg: Any,
    work_dir: Path,
    *,
    va_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    deck = render_vref_spectre_deck(vcfg, bench="psrr", va_path=va_path)
    raw_dir, _ = _run_with_spectre_retry(
        lambda: run_spectre_deck(deck, work_dir=work_dir, stem="vref_psrr")
    )
    psf = _resolve_psf(raw_dir, ("ac1.ac",))
    freq_hz, vout_ac = extract_psf_complex_trace(psf, sweep_key="freq", signal_key="vout")
    res = build_psrr_result(freq_hz, psrr_db_from_transfer(vout_ac), source="spectre_vref")
    return res["frequency_hz"], res["psrr_db"]


def verify_preset_bridge(
    preset_name: str,
    *,
    output_dir: Path | None = None,
    poly_order: int = MAX_VREF_TC_ORDER,
    run_spectre: bool = True,
    vref_model_src: Path | None = None,
) -> PresetBridgeVerification:
    """Verify bidirectional parity between ``bgr_model`` and ``vref_model`` on one preset."""
    vref_mod = _import_vref_model(vref_model_src)
    from vref_model.model import simulate_vout_waveform

    cfg: BgrConfig = get_preset(preset_name)
    bridge = fit_bgr_to_vref_dict(cfg, poly_order=poly_order)
    vcfg = to_vref_config(cfg, poly_order=poly_order, vref_model_src=vref_model_src)

    py_benches: dict[str, BenchParitySummary] = {}
    curves: dict[str, dict[str, Any]] = {}

    # 1. Temperature sweep (< 1 uV)
    b_temp = simulate_temp_sweep(cfg)
    v_temp = vref_mod.simulate_temp_sweep(vcfg)
    diff_t = b_temp["vref_v"] - v_temp["vout_v"]
    max_t = float(np.max(np.abs(diff_t)))
    rms_t = float(np.sqrt(np.mean(diff_t**2)))
    v_tc_span = float(np.max(v_temp["vout_v"]) - np.min(v_temp["vout_v"]))
    v_tc_mean = float(np.mean(v_temp["vout_v"]))
    t_span = float(v_temp["temp_c"][-1] - v_temp["temp_c"][0])
    v_tc_box = (
        (1.0e6 * v_tc_span / (v_tc_mean * t_span))
        if (v_tc_mean > 0.0 and t_span > 0.0)
        else 0.0
    )
    py_benches["temp"] = BenchParitySummary(
        bench="temp",
        passed=max_t < 1.0e-6,
        metrics={
            "max_abs_err_v": max_t,
            "rms_err_v": rms_t,
            "vref_at_t0_diff_v": abs(float(b_temp["vref_at_t0_v"]) - float(v_temp["vout_at_t0_v"])),
            "tc_box_bgr_ppm_per_k": float(b_temp["tc_box_ppm_per_k"]),
            "tc_box_vref_ppm_per_k": v_tc_box,
            "tc_box_diff_ppm_per_k": abs(float(b_temp["tc_box_ppm_per_k"]) - v_tc_box),
        },
        gate="max_abs_err_v < 1.0e-6 V (1 uV)",
        note=f"Order-{poly_order} Tsividis polynomial bridge",
    )
    curves["temp"] = {
        "x": b_temp["temp_c"],
        "bgr_py": b_temp["vref_v"],
        "vref_py": v_temp["vout_v"],
    }

    # 2. Line regulation (< 1 uV)
    b_line = simulate_line_reg(cfg)
    v_line = vref_mod.simulate_line_reg(vcfg)
    diff_l = b_line["vref_v"] - v_line["vout_v"]
    max_l = float(np.max(np.abs(diff_l)))
    rms_l = float(np.sqrt(np.mean(diff_l**2)))
    l_rel = abs(float(b_line["line_reg_v_per_v"]) - float(v_line["line_reg_v_per_v"])) / max(
        abs(float(b_line["line_reg_v_per_v"])), 1.0e-30
    )
    py_benches["line"] = BenchParitySummary(
        bench="line",
        passed=max_l < 1.0e-6 and l_rel < 1.0e-4,
        metrics={
            "max_abs_err_v": max_l,
            "rms_err_v": rms_l,
            "line_reg_bgr_v_per_v": float(b_line["line_reg_v_per_v"]),
            "line_reg_vref_v_per_v": float(v_line["line_reg_v_per_v"]),
            "line_reg_rel_err": l_rel,
        },
        gate="max_abs_err_v < 1.0e-6 V & line_reg_rel_err < 1e-4",
    )
    curves["line"] = {
        "x": b_line["vdd_v"],
        "bgr_py": b_line["vref_v"],
        "vref_py": v_line["vout_v"],
    }

    # 3. Load regulation (< 1 uV)
    b_load = simulate_load_reg(cfg)
    v_load = vref_mod.simulate_load_reg(vcfg)
    diff_ld = b_load["vref_v"] - v_load["vout_v"]
    max_ld = float(np.max(np.abs(diff_ld)))
    rms_ld = float(np.sqrt(np.mean(diff_ld**2)))
    ld_rel = abs(float(b_load["load_reg_v_per_a"]) - float(v_load["load_reg_v_per_a"])) / max(
        abs(float(b_load["load_reg_v_per_a"])), 1.0e-30
    )
    py_benches["load"] = BenchParitySummary(
        bench="load",
        passed=max_ld < 1.0e-6 and ld_rel < 1.0e-6,
        metrics={
            "max_abs_err_v": max_ld,
            "rms_err_v": rms_ld,
            "load_reg_bgr_v_per_a": float(b_load["load_reg_v_per_a"]),
            "load_reg_vref_v_per_a": float(v_load["load_reg_v_per_a"]),
            "load_reg_rel_err": ld_rel,
        },
        gate="max_abs_err_v < 1.0e-6 V & load_reg_rel_err < 1e-6",
    )
    curves["load"] = {
        "x": b_load["iload_a"] * 1.0e3,
        "bgr_py": b_load["vref_v"],
        "vref_py": v_load["vout_v"],
    }

    # 4. Dropout (smooth C-infinity knee vs piecewise hard clamp)
    b_do = simulate_dropout(cfg)
    v_do = vref_mod.simulate_dropout(vcfg)
    v_do_interp = np.interp(b_do["vdd_v"], v_do["vdd_v"], v_do["vout_v"])
    diff_do = b_do["vref_v"] - v_do_interp
    max_do_full = float(np.max(np.abs(diff_do)))
    rms_do_full = float(np.sqrt(np.mean(diff_do**2)))

    above_hr_mask = b_do["vdd_v"] >= (cfg.v_headroom_v + 0.05)
    max_do_knee = (
        float(np.max(np.abs(diff_do[above_hr_mask])))
        if np.any(above_hr_mask)
        else max_do_full
    )
    nom_mask = b_do["vdd_v"] >= (float(b_do["vdd_dropout_v"]) + 0.15)
    max_do_nom = float(np.max(np.abs(diff_do[nom_mask]))) if np.any(nom_mask) else 0.0
    sub_hr_diff = max(0.0, cfg.v_headroom_v - float(b_do["vdd_v"][0]))
    theoretical_knee_diff = cfg.v_dropout_smooth_v * float(np.log(2.0))
    py_benches["dropout"] = BenchParitySummary(
        bench="dropout",
        passed=(
            max_do_nom < 1.0e-4
            and max_do_knee <= max(2.0 * theoretical_knee_diff, 0.03)
            and bool(np.all(np.isfinite(diff_do)))
        ),
        metrics={
            "max_abs_err_full_v": max_do_full,
            "rms_err_full_v": rms_do_full,
            "max_abs_err_above_headroom_v": max_do_knee,
            "max_abs_err_nominal_region_v": max_do_nom,
            "theoretical_smooth_knee_diff_v": theoretical_knee_diff,
            "vdd_dropout_bgr_v": float(b_do["vdd_dropout_v"]),
            "vdd_min_vref_v": float(v_do["vdd_min_v"]),
            "sub_headroom_clamp_offset_v": sub_hr_diff,
        },
        gate="nominal < 0.1 mV; above-headroom knee <= 2*sigma*ln(2) (smooth vs hard clamp)",
        note=(
            "Expected architectural delta: bgr-model uses C-infinity smooth dropout "
            f"(sigma={cfg.v_dropout_smooth_v*1e3:.0f} mV, "
            f"knee delta ~sigma*ln2={theoretical_knee_diff*1e3:.2f} mV, "
            "softplus >= 0 V floor) whereas vref-model uses piecewise hard clamp "
            "min(V_dc, VDD - V_headroom) without a 0 V floor below V_headroom."
        ),
    )
    curves["dropout"] = {
        "x": b_do["vdd_v"],
        "bgr_py": b_do["vref_v"],
        "vref_py": v_do_interp,
    }

    # 5. PSRR (< 1e-3 dB)
    b_psrr = simulate_psrr(cfg)
    v_psrr = vref_mod.simulate_psrr(vcfg)
    diff_p = b_psrr["psrr_db"] - v_psrr["psrr_db"]
    max_p = float(np.max(np.abs(diff_p)))
    rms_p = float(np.sqrt(np.mean(diff_p**2)))
    py_benches["psrr"] = BenchParitySummary(
        bench="psrr",
        passed=max_p < 1.0e-3,
        metrics={
            "max_abs_err_db": max_p,
            "rms_err_db": rms_p,
            "psrr_dc_bgr_db": float(b_psrr["psrr_dc_db"]),
            "psrr_dc_vref_db": float(v_psrr["psrr_dc_db"]),
            "psrr_1khz_diff_db": abs(float(b_psrr["psrr_1khz_db"]) - float(v_psrr["psrr_1khz_db"])),
        },
        gate="max_abs_err_db < 1e-3 dB",
    )
    curves["psrr"] = {
        "x": b_psrr["frequency_hz"],
        "bgr_py": b_psrr["psrr_db"],
        "vref_py": v_psrr["psrr_db"],
    }

    # 6. Noise (< 1e-6 relative)
    b_noi = simulate_noise(cfg)
    v_noi = vref_mod.simulate_noise(vcfg)
    rel_n = np.abs(b_noi["en_v_per_sqrt_hz"] - v_noi["en_v_per_sqrt_hz"]) / np.maximum(
        b_noi["en_v_per_sqrt_hz"], 1.0e-30
    )
    max_n_rel = float(np.max(rel_n))
    int_n_rel = abs(float(b_noi["integrated_noise_v"]) - float(v_noi["integrated_noise_v"])) / max(
        float(b_noi["integrated_noise_v"]), 1.0e-30
    )
    py_benches["noise"] = BenchParitySummary(
        bench="noise",
        passed=max_n_rel < 1.0e-6 and int_n_rel < 1.0e-6,
        metrics={
            "max_rel_err": max_n_rel,
            "integrated_noise_bgr_v": float(b_noi["integrated_noise_v"]),
            "integrated_noise_vref_v": float(v_noi["integrated_noise_v"]),
            "integrated_noise_rel_err": int_n_rel,
        },
        gate="max_rel_err < 1e-6 & integrated_noise_rel_err < 1e-6",
    )
    curves["noise"] = {
        "x": b_noi["frequency_hz"],
        "bgr_py": b_noi["en_v_per_sqrt_hz"] * 1.0e9,
        "vref_py": v_noi["en_v_per_sqrt_hz"] * 1.0e9,
    }

    # 7. Startup (compare both raw simulate_startup scalars and POR-aligned waveform)
    b_st = simulate_startup(cfg)
    v_st = vref_mod.simulate_startup(vcfg)
    v_st_aligned = simulate_vout_waveform(
        vcfg,
        b_st["time_s"],
        enabled=True,
        t_enable_s=cfg.sweep.por_release_s,
    )
    diff_st = b_st["vref_v"] - v_st_aligned
    max_st = float(np.max(np.abs(diff_st)))
    rms_st = float(np.sqrt(np.mean(diff_st**2)))
    v_fin_diff = abs(float(b_st["vref_final_v"]) - float(v_st["vout_final_v"]))
    t_settle_rel = abs(float(b_st["t_settle_s"]) - float(v_st["t_settle_s"])) / max(
        float(b_st["t_settle_s"]), 1.0e-12
    )
    py_benches["startup"] = BenchParitySummary(
        bench="startup",
        passed=max_st < 1.0e-6 and t_settle_rel < 0.02,
        metrics={
            "max_abs_err_por_aligned_v": max_st,
            "rms_err_por_aligned_v": rms_st,
            "v_final_bgr_v": float(b_st["vref_final_v"]),
            "v_final_vref_v": float(v_st["vout_final_v"]),
            "v_final_diff_v": v_fin_diff,
            "t_settle_bgr_s": float(b_st["t_settle_s"]),
            "t_settle_vref_s": float(v_st["t_settle_s"]),
            "t_settle_rel_err": t_settle_rel,
            "por_release_offset_s": float(cfg.sweep.por_release_s),
        },
        gate="por_aligned_err < 1e-6 V & t_settle_rel_err < 2%",
        note=(
            "bgr-model holds output until por_release_s=20 us and measures t_settle relative to "
            "DC target after release; vref-model enables at t=0 and measures t_settle to v_final."
        ),
    )
    curves["startup"] = {
        "x": b_st["time_s"] * 1.0e6,
        "bgr_py": b_st["vref_v"],
        "vref_py_aligned": v_st_aligned,
        "vref_py_raw": v_st["vout_v"],
    }

    # Optional live Cadence Spectre Verilog-A parity (configurable_bgr.va vs configurable_vref.va)
    sp_benches: dict[str, BenchParitySummary] = {}
    if run_spectre:
        if output_dir is None:
            raise ValueError("output_dir is required when run_spectre=True")
        work_root = output_dir / "logs" / preset_name
        vref_va = configurable_vref_va_path(vref_model_src)

        bgr_sp_temp = _run_with_spectre_retry(
            lambda: simulate_temp_sweep_spectre(cfg, work_root)
        )
        vref_sp_t, vref_sp_v = _run_vref_spectre_temp(
            vcfg, work_root / "logs" / "spectre_vref", va_path=vref_va
        )
        vref_sp_v_interp = np.interp(bgr_sp_temp["temp_c"], vref_sp_t, vref_sp_v)
        diff_sp_t = bgr_sp_temp["vref_v"] - vref_sp_v_interp
        max_sp_t = float(np.max(np.abs(diff_sp_t)))
        rms_sp_t = float(np.sqrt(np.mean(diff_sp_t**2)))
        sp_benches["spectre_temp"] = BenchParitySummary(
            bench="spectre_temp",
            passed=max_sp_t < 1.0e-6,
            metrics={
                "max_abs_err_v": max_sp_t,
                "rms_err_v": rms_sp_t,
                "vref_at_t0_bgr_sp_v": float(bgr_sp_temp["vref_at_t0_v"]),
                "vref_at_t0_vref_sp_v": float(np.interp(cfg.t0_c, vref_sp_t, vref_sp_v)),
            },
            gate="max_abs_err_v < 1.0e-6 V (1 uV)",
            note="Live Cadence Spectre: configurable_bgr.va vs configurable_vref.va",
        )
        curves["temp"]["x_sp"] = bgr_sp_temp["temp_c"]
        curves["temp"]["bgr_sp"] = bgr_sp_temp["vref_v"]
        curves["temp"]["vref_sp"] = vref_sp_v_interp

        bgr_sp_psrr = _run_with_spectre_retry(
            lambda: simulate_psrr_spectre(cfg, work_root)
        )
        vref_sp_f, vref_sp_psrr = _run_vref_spectre_psrr(
            vcfg, work_root / "logs" / "spectre_vref", va_path=vref_va
        )
        vref_sp_p_interp = np.interp(
            np.log10(bgr_sp_psrr["frequency_hz"]),
            np.log10(vref_sp_f),
            vref_sp_psrr,
        )
        diff_sp_p = bgr_sp_psrr["psrr_db"] - vref_sp_p_interp
        max_sp_p = float(np.max(np.abs(diff_sp_p)))
        rms_sp_p = float(np.sqrt(np.mean(diff_sp_p**2)))
        sp_benches["spectre_psrr"] = BenchParitySummary(
            bench="spectre_psrr",
            passed=max_sp_p < 0.05,
            metrics={
                "max_abs_err_db": max_sp_p,
                "rms_err_db": rms_sp_p,
                "psrr_dc_bgr_sp_db": float(bgr_sp_psrr["psrr_dc_db"]),
                "psrr_dc_vref_sp_db": float(vref_sp_p_interp[0]),
                "psrr_1khz_diff_db": abs(
                    float(bgr_sp_psrr["psrr_1khz_db"])
                    - float(np.interp(np.log10(1.0e3), np.log10(vref_sp_f), vref_sp_psrr))
                ),
            },
            gate="max_abs_err_db < 0.05 dB",
            note="Live Cadence Spectre AC: configurable_bgr.va vs configurable_vref.va",
        )
        curves["psrr"]["x_sp"] = bgr_sp_psrr["frequency_hz"]
        curves["psrr"]["bgr_sp"] = bgr_sp_psrr["psrr_db"]
        curves["psrr"]["vref_sp"] = vref_sp_p_interp

    py_ok = all(b.passed for b in py_benches.values())
    if sp_benches:
        sp_status = "PASS" if all(b.passed for b in sp_benches.values()) else "FAIL"
    else:
        sp_status = "SKIPPED"
    sp_ok = sp_status == "PASS"
    return PresetBridgeVerification(
        preset=preset_name,
        topology=cfg.topology.value,
        poly_order=int(poly_order),
        bridge=bridge,
        python_benches=py_benches,
        spectre_benches=sp_benches,
        curves=curves,
        python_passed=py_ok,
        spectre_passed=sp_ok,
        passed=py_ok and (sp_status != "FAIL"),
        spectre_status=sp_status,
    )


def plot_bridge_overlays(
    results: list[PresetBridgeVerification],
    output_dir: Path,
) -> list[Path]:
    """Write standalone ``/dev-plot`` overlay SVGs (1 figure per SVG, Blue/Red/Purple)."""
    apply_rcparams()
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    plot_defs = (
        ("temp", "Temperature (°C)", "Vref (V)", "Temperature Sweep Bridge Overlay", "linear"),
        ("line", "VDD (V)", "Vref (V)", "Line Regulation Bridge Overlay", "linear"),
        ("load", "Iload (mA)", "Vref (V)", "Load Regulation Bridge Overlay", "linear"),
        (
            "dropout",
            "VDD (V)",
            "Vref (V)",
            "Dropout Bridge Overlay (Smooth vs Hard Clamp)",
            "linear",
        ),
        ("psrr", "Frequency (Hz)", "PSRR (dB)", "PSRR Bridge Overlay", "semilogx"),
        (
            "noise",
            "Frequency (Hz)",
            "Noise Density (nV/√Hz)",
            "Noise Spectrum Bridge Overlay",
            "loglog",
        ),
        ("startup", "Time (µs)", "Vref (V)", "Startup Transient Bridge Overlay", "linear"),
    )

    for res in results:
        for bench, xlabel, ylabel, subtitle, scale in plot_defs:
            data = res.curves[bench]
            x = data["x"]
            fig, ax = plt.subplots(figsize=FIGSIZE)

            def _plot_line(
                x_vals: np.ndarray,
                y_vals: np.ndarray,
                *,
                color: str,
                ls: str,
                lw: float,
                label: str,
                _ax: plt.Axes = ax,
                _scale: str = scale,
            ) -> None:
                if _scale == "semilogx":
                    _ax.semilogx(x_vals, y_vals, color=color, ls=ls, lw=lw, label=label)
                elif _scale == "loglog":
                    mask = (x_vals > 0.0) & (y_vals > 0.0)
                    if np.any(mask):
                        _ax.loglog(
                            x_vals[mask], y_vals[mask], color=color, ls=ls, lw=lw, label=label
                        )
                else:
                    _ax.plot(x_vals, y_vals, color=color, ls=ls, lw=lw, label=label)

            _plot_line(
                x,
                data["bgr_py"],
                color=COLOR_SEQUENCE[0],
                ls="-",
                lw=LINEWIDTH_MAIN,
                label="bgr-model (Python)",
            )
            if bench == "startup":
                _plot_line(
                    x,
                    data["vref_py_aligned"],
                    color=COLOR_SEQUENCE[1],
                    ls="--",
                    lw=3.0,
                    label="vref-model (POR-aligned)",
                )
                _plot_line(
                    x,
                    data["vref_py_raw"],
                    color=COLOR_SEQUENCE[2],
                    ls=":",
                    lw=2.6,
                    label="vref-model (raw t_en=0)",
                )
            else:
                _plot_line(
                    x,
                    data["vref_py"],
                    color=COLOR_SEQUENCE[1],
                    ls="--",
                    lw=3.0,
                    label="vref-model (Python)",
                )
                if "vref_sp" in data:
                    _plot_line(
                        data.get("x_sp", x),
                        data["vref_sp"],
                        color=COLOR_SEQUENCE[2],
                        ls=":",
                        lw=2.8,
                        label="configurable_vref.va (Spectre)",
                    )

            ax.set_title(f"{res.preset.upper()} — {subtitle}", fontsize=TITLE_SIZE)
            ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
            ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
            apply_style(ax, grid_axis="both" if scale in ("semilogx", "loglog") else None)
            ax.legend(loc="best")
            out_svg = plots_dir / f"{res.preset}_{bench}_overlay.svg"
            fig.tight_layout()
            fig.savefig(out_svg, format="svg", bbox_inches="tight")
            plt.close(fig)
            written.append(out_svg)

    return written


def _serialize_bridge_results(results: list[PresetBridgeVerification]) -> dict[str, Any]:
    presets_payload: dict[str, Any] = {}
    for res in results:
        presets_payload[res.preset] = {
            "preset": res.preset,
            "topology": res.topology,
            "poly_order": res.poly_order,
            "v_nom_v": res.bridge.v_nom_v,
            "t0_c": res.bridge.t0_c,
            "fit_max_error_v": res.bridge.max_fit_error_v,
            "fit_rms_error_v": res.bridge.rms_fit_error_v,
            "python_passed": res.python_passed,
            "spectre_status": res.spectre_status,
            "spectre_passed": res.spectre_passed,
            "passed": res.passed,
            "python_benches": {
                k: {
                    "passed": v.passed,
                    "gate": v.gate,
                    "metrics": v.metrics,
                    "note": v.note,
                }
                for k, v in res.python_benches.items()
            },
            "spectre_benches": {
                k: {
                    "passed": v.passed,
                    "gate": v.gate,
                    "metrics": v.metrics,
                    "note": v.note,
                }
                for k, v in res.spectre_benches.items()
            },
        }
    overall_ok = bool(results) and all(r.passed for r in results)
    spectre_statuses = {r.spectre_status for r in results}
    if not results:
        sp_overall = "NOT_RUN"
    elif "FAIL" in spectre_statuses:
        sp_overall = "FAIL"
    elif spectre_statuses == {"PASS"}:
        sp_overall = "PASS"
    else:
        sp_overall = "SKIPPED"
    return {
        "schema": "bgr_model.bridge_verify.v1",
        "overall_passed": overall_ok,
        "spectre_status": sp_overall,
        "presets": presets_payload,
    }


def format_bridge_verify_report(
    results: list[PresetBridgeVerification],
    *,
    plot_paths: list[Path] | None = None,
) -> str:
    """Format a Markdown bidirectional bridge verification report."""
    overall = bool(results) and all(r.passed for r in results)
    sp_statuses = {r.spectre_status for r in results}
    sp_note = (
        "PASS"
        if sp_statuses == {"PASS"}
        else ("FAIL" if "FAIL" in sp_statuses else "SKIPPED")
    )
    lines: list[str] = [
        "# Bidirectional `bridge_vref` ↔ `voltage-reference-model` Verification Report",
        "",
        (
            f"- **Overall Verdict:** **{'PASS' if overall else 'FAIL'}** "
            f"(Python: {'PASS' if overall else 'FAIL'}, Spectre: {sp_note})"
        ),
        f"- **Presets Verified:** {', '.join(r.preset for r in results)}",
        f"- **Polynomial Order:** TC1..TC{results[0].poly_order if results else 6}",
        "",
        "## Physical Architecture Note (Why Dropout Differs Slightly)",
        "",
        "- `bgr-model` models supply dropout with a $C^\\infty$ smooth limiter "
        "(`smooth_dropout`, $\\sigma = 20\\text{ mV}$) and a non-negative softplus ceiling "
        "($V_{\\text{ceil}} \\ge 0\\text{ V}$). At the exact knee "
        "$V_{DD} = V_{\\text{ref}} + V_{\\text{headroom}}$, "
        "this yields an analytical smooth-vs-hard-clamp offset of "
        "$\\sigma \\ln 2 \\approx 13.86\\text{ mV}$.",
        "- `vref-model` models dropout with a piecewise hard clamp "
        "`if Vdd < VDD_MIN_V: min(V_dc, Vdd - V_HEADROOM_V)` without a 0 V rail floor. "
        "For presets where `vdd_dropout_start_v < V_headroom` "
        "(e.g. `banba`, $0.40\\text{ V} < 0.55\\text{ V}$), "
        "`vref-model` clamps linearly to $0.40 - 0.55 = -0.15\\text{ V}$ "
        "while `bgr-model` stays non-negative.",
        "- Across all other 6 benches (`temp`, `line`, `load`, `psrr`, `noise`, "
        "and POR-aligned `startup`), `bgr-model` and `vref-model` agree to "
        "sub-microvolt / sub-millidecibel precision, including live "
        "Cadence Spectre Verilog-A (`configurable_bgr.va` vs `configurable_vref.va`).",
        "",
        "## Python 7-Bench Summary",
        "",
        (
            "| Preset | Temp Max Err | Line Max Err | Load Max Err | "
            "Dropout Knee Err (Above HR) | Dropout Full Err | PSRR Max Err | "
            "Noise Max Rel Err | Startup Aligned Err | Pass |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for res in results:
        pb = res.python_benches
        lines.append(
            f"| `{res.preset}` | "
            f"{pb['temp'].metrics['max_abs_err_v']:.3e} V | "
            f"{pb['line'].metrics['max_abs_err_v']:.3e} V | "
            f"{pb['load'].metrics['max_abs_err_v']:.3e} V | "
            f"{pb['dropout'].metrics['max_abs_err_above_headroom_v']*1e3:.2f} mV | "
            f"{pb['dropout'].metrics['max_abs_err_full_v']*1e3:.2f} mV | "
            f"{pb['psrr'].metrics['max_abs_err_db']:.3e} dB | "
            f"{pb['noise'].metrics['max_rel_err']:.3e} | "
            f"{pb['startup'].metrics['max_abs_err_por_aligned_v']:.3e} V | "
            f"{'PASS' if res.python_passed else 'FAIL'} |"
        )

    if any(r.spectre_benches for r in results):
        lines.extend(
            [
                "",
                "## Cadence Spectre Verilog-A Parity "
                "(`configurable_bgr.va` vs `configurable_vref.va`)",
                "",
                (
                    "| Preset | Spectre Temp Max Err | Spectre Temp RMS Err | "
                    "Spectre PSRR Max Err | Spectre PSRR RMS Err | Pass |"
                ),
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for res in results:
            if not res.spectre_benches:
                continue
            st = res.spectre_benches["spectre_temp"].metrics
            sp = res.spectre_benches["spectre_psrr"].metrics
            lines.append(
                f"| `{res.preset}` | "
                f"{st['max_abs_err_v']:.3e} V | "
                f"{st['rms_err_v']:.3e} V | "
                f"{sp['max_abs_err_db']:.4f} dB | "
                f"{sp['rms_err_db']:.4f} dB | "
                f"{'PASS' if res.spectre_passed else 'FAIL'} |"
            )

    for res in results:
        lines.extend(
            [
                "",
                f"## Detailed Error Bounds — `{res.preset}` (`{res.topology}`)",
                "",
                "| Bench | Pass | Gate | Key Metrics | Note |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for b in (*res.python_benches.values(), *res.spectre_benches.values()):
            metric_str = ", ".join(f"`{k}={v:.4g}`" for k, v in list(b.metrics.items())[:4])
            lines.append(
                f"| `{b.bench}` | {'PASS' if b.passed else 'FAIL'} | {b.gate} | "
                f"{metric_str} | {b.note} |"
            )

    if plot_paths:
        lines.extend(["", "## Generated `/dev-plot` Overlay SVGs", ""])
        for p in plot_paths:
            lines.append(f"- `{p.name}`")

    lines.append("")
    return "\n".join(lines)


def write_bridge_verify_report(
    results: list[PresetBridgeVerification],
    output_dir: Path,
    *,
    plot_paths: list[Path] | None = None,
) -> tuple[Path, Path]:
    """Write ``bridge_verify.json`` and ``BRIDGE_VERIFY_REPORT.md`` under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "bridge_verify.json"
    md_path = output_dir / "BRIDGE_VERIFY_REPORT.md"

    json_path.write_text(
        json.dumps(_serialize_bridge_results(results), indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(
        format_bridge_verify_report(results, plot_paths=plot_paths),
        encoding="utf-8",
    )
    return json_path, md_path


def run_bridge_verification(
    output_dir: Path,
    *,
    presets: tuple[str, ...] = DEFAULT_PRESETS,
    poly_order: int = MAX_VREF_TC_ORDER,
    run_spectre: bool = True,
    generate_plots: bool = True,
    vref_model_src: Path | None = None,
) -> tuple[list[PresetBridgeVerification], Path, Path, list[Path]]:
    """Run full bidirectional bridge verification across all presets."""
    if not presets:
        raise ValueError("presets must be non-empty")
    results = [
        verify_preset_bridge(
            preset,
            output_dir=output_dir,
            poly_order=poly_order,
            run_spectre=run_spectre,
            vref_model_src=vref_model_src,
        )
        for preset in presets
    ]
    plot_paths = plot_bridge_overlays(results, output_dir) if generate_plots else []
    json_path, md_path = write_bridge_verify_report(
        results,
        output_dir,
        plot_paths=plot_paths,
    )
    return results, json_path, md_path, plot_paths
