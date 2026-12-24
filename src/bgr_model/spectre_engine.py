"""True zero-replay Cadence Spectre Verilog-A engine with automatic ahdlSimDB cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np

from bgr_model.config import BgrConfig
from bgr_model.core import IbiasSweepResult, build_ibias_sweep_result
from bgr_model.dropout import DropoutResult, build_dropout_result
from bgr_model.io import (
    extract_psf_complex_trace,
    extract_psf_real_trace,
    package_root,
    parse_psfascii,
)
from bgr_model.line_reg import LineRegResult, build_line_reg_result
from bgr_model.load_reg import LoadRegResult, build_load_reg_result
from bgr_model.mismatch import (
    MismatchDraw,
    MismatchResult,
    apply_mismatch_draw,
    build_mismatch_result,
    generate_mismatch_draws,
    select_optimal_trim_code,
)
from bgr_model.noise import (
    NoiseSimulationResult,
    build_noise_result,
    noise_topology_mode,
    resolve_noise_loop_bw_hz,
    resolve_physical_noise,
)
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

DEFAULT_SPECTRE_TIMEOUT_S = 60.0


class SpectreNotFoundError(RuntimeError):
    """Raised when Cadence Spectre is not available."""


def find_spectre_executable() -> str:
    """Return Spectre binary path or raise ``SpectreNotFoundError``."""
    for candidate in (
        shutil.which("spectre"),
        "/eda/cadence/SPECTRE241/tools/bin/spectre",
        "/eda/cadence/SPECTRE231/tools/bin/spectre",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SpectreNotFoundError("Cadence Spectre not found on PATH.")


def _spectre_env() -> dict[str, str]:
    """Return subprocess environment with Cadence license when available."""
    env = os.environ.copy()
    if "LM_LICENSE_FILE" not in env and "CDS_LIC_FILE" not in env:
        lic = Path("/eda/cadence/license.dat")
        if lic.is_file():
            env["CDS_LIC_FILE"] = str(lic)
            env["LM_LICENSE_FILE"] = str(lic)
    return env


def _fmt(value: float) -> str:
    """Format a float with full Spectre precision."""
    return f"{value:.12g}"


def veriloga_source_path() -> Path:
    """Return the absolute path to ``veriloga/configurable_bgr.va`` (checkout or packaged)."""
    repo_va = (package_root() / "veriloga" / "configurable_bgr.va").resolve()
    if repo_va.is_file():
        return repo_va
    pkg_va = (Path(__file__).resolve().parent / "_data" / "configurable_bgr.va").resolve()
    if pkg_va.is_file():
        return pkg_va
    return repo_va


def cleanup_ahdl_sim_db(work_dir: Path) -> int:
    """Remove all ``*ahdlSimDB*`` directories created by Spectre under ``work_dir``."""
    removed = 0
    if not work_dir.is_dir():
        return 0
    for item in list(work_dir.glob("*ahdlSimDB*")):
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
            removed += 1
        elif item.is_file():
            item.unlink(missing_ok=True)
            removed += 1
    return removed


def _instance_param_block(
    cfg: BgrConfig,
    *,
    trim_code_expr: str | None = None,
    include_ibias: bool = False,
) -> str:
    """Render Spectre instance parameters for ``configurable_bgr`` or ``configurable_bgr_ibias``."""
    trim_val = str(int(cfg.trim_code)) if trim_code_expr is None else trim_code_expr
    lines = [
        f"+ T0_C={_fmt(cfg.t0_c)}",
        f"+ VG0_V={_fmt(cfg.vg0_v)}",
        f"+ VBE0_V={_fmt(cfg.vbe0_v)}",
        f"+ ETA={_fmt(cfg.eta)}",
        f"+ ALPHA={_fmt(cfg.alpha)}",
        f"+ N_AREA_RATIO={_fmt(cfg.n_area_ratio)}",
        f"+ PTAT_GAIN_MULT={_fmt(cfg.ptat_gain_mult)}",
        f"+ R2_OVER_R1={_fmt(cfg.effective_r2_over_r1)}",
        f"+ R1_TC_PPM_PER_K={_fmt(cfg.r1_tc_ppm_per_k)}",
        f"+ R2_TC_PPM_PER_K={_fmt(cfg.r2_tc_ppm_per_k)}",
        f"+ R3_TC_PPM_PER_K={_fmt(cfg.r3_tc_ppm_per_k)}",
        f"+ R1_TC2_PPM_PER_K2={_fmt(cfg.r1_tc2_ppm_per_k2)}",
        f"+ R2_TC2_PPM_PER_K2={_fmt(cfg.r2_tc2_ppm_per_k2)}",
        f"+ R3_TC2_PPM_PER_K2={_fmt(cfg.r3_tc2_ppm_per_k2)}",
        f"+ CURV_COMP_GAIN={_fmt(cfg.curv_comp_gain)}",
        f"+ BETA_0={_fmt(cfg.beta_0)}",
        f"+ BETA_XTB={_fmt(cfg.beta_xtb)}",
        f"+ I_BRANCH_A={_fmt(cfg.i_branch_a)}",
        f"+ R_BASE_ERR_OHM={_fmt(cfg.r_base_err_ohm)}",
    ]
    if include_ibias:
        lines.append(f"+ IBIAS_PTAT_FRAC={_fmt(cfg.ibias_ptat_frac)}")
    noise = cfg.noise
    lines.extend(
        [
            f"+ VOS_V={_fmt(cfg.vos_v)}",
            f"+ OUT_SCALE={_fmt(cfg.out_scale)}",
            f"+ TRIM_BITS={int(cfg.trim_bits)}",
            f"+ TRIM_CODE={trim_val}",
            f"+ TRIM_LSB_FRAC={_fmt(cfg.trim_lsb_frac)}",
            f"+ TRIM_BOW_FRAC={_fmt(cfg.trim_bow_frac)}",
            f"+ VDD_NOM_V={_fmt(cfg.vdd_nom_v)}",
            f"+ V_HEADROOM_V={_fmt(cfg.v_headroom_v)}",
            f"+ V_DROPOUT_SMOOTH_V={_fmt(cfg.v_dropout_smooth_v)}",
            f"+ LINE_REG_V_PER_V={_fmt(cfg.effective_line_reg_v_per_v)}",
            f"+ PSRR_DC_DB={_fmt(cfg.psrr_dc_db)}",
            f"+ LINE_POLE_HZ={_fmt(cfg.line_pole_hz)}",
            f"+ PSRR_ZERO_HZ={_fmt(cfg.psrr_zero_hz)}",
            f"+ PSRR_ORDER={int(cfg.psrr_order)}",
            f"+ R_OUT_OHM={_fmt(cfg.r_out_ohm)}",
            f"+ IQ_A={_fmt(cfg.iq_a)}",
            f"+ IQ_TC_A_PER_C={_fmt(cfg.iq_tc_a_per_c)}",
            f"+ IQ_OFF_A={_fmt(cfg.iq_off_a)}",
            f"+ TAU_START_S={_fmt(cfg.tau_start_s)}",
            f"+ V_INIT_V={_fmt(cfg.v_init_v)}",
            f"+ EN_WHITE_V_PER_SQRT_HZ={_fmt(noise.en_white_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_1HZ_V_PER_SQRT_HZ={_fmt(noise.en_flicker_1hz_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_EF={_fmt(noise.en_flicker_ef)}",
            f"+ EN_LP_POLE_HZ={_fmt(noise.en_lp_pole_hz)}",
            f"+ ENABLE_NOISE={1.0 if noise.enabled else 0.0}",
            f"+ NOISE_MODE={1 if noise.is_physical else 0}",
            f"+ NOISE_TOPO_MODE={noise_topology_mode(cfg)}",
            f"+ EN_OP_WHITE_V_PER_SQRT_HZ={_fmt(noise.opamp_en_white_v_per_sqrt_hz)}",
            f"+ EN_OP_FLICKER_1HZ_V_PER_SQRT_HZ={_fmt(noise.opamp_en_flicker_1hz_v_per_sqrt_hz)}",
            f"+ R1_OHM={_fmt(noise.r1_ohm or 0.0)}",
            f"+ BJT_RB_OHM={_fmt(noise.bjt_rb_ohm)}",
            f"+ EN_MIRROR_WHITE_V_PER_SQRT_HZ={_fmt(noise.mirror_en_white_v_per_sqrt_hz)}",
            (
                "+ EN_MIRROR_FLICKER_1HZ_V_PER_SQRT_HZ="
                f"{_fmt(noise.mirror_en_flicker_1hz_v_per_sqrt_hz)}"
            ),
            f"+ NOISE_LOOP_BW_HZ={_fmt(resolve_noise_loop_bw_hz(cfg))}",
        ]
    )
    return "\n".join(lines)


def render_spectre_deck(
    cfg: BgrConfig,
    *,
    bench: str,
    va_path: Path | None = None,
    vdd_v: float | None = None,
    temp_c: float | None = None,
) -> str:
    """Render a self-contained Spectre deck for any of the standard or P1 benches."""
    va = veriloga_source_path() if va_path is None else va_path.resolve()
    inst = f"I_bgr (vref vdd 0 en por) configurable_bgr\n{_instance_param_block(cfg)}"
    temp_op = cfg.t0_c if temp_c is None else float(temp_c)
    header = (
        f"// configurable_bgr Spectre {bench} bench\n"
        f"simulator lang=spectre\n"
        f"global 0\n"
        f'ahdl_include "{va}"\n'
        f"opts options temp={_fmt(temp_op)} tnom={_fmt(cfg.t0_c)}\n"
    )

    if bench == "temp_sweep":
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12\n"
            + "save vref\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=temp start={_fmt(cfg.sweep.temp_start_c)} "
            + f"stop={_fmt(cfg.sweep.temp_stop_c)} lin={max(int(cfg.sweep.temp_points) - 1, 1)}\n"
        )

    if bench == "ibias_sweep":
        ibias_inst = (
            "I_bgr (vref ibias vdd 0 en por) configurable_bgr_ibias\n"
            + _instance_param_block(cfg, include_ibias=True)
        )
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + "Vibias (ibias 0) vsource dc=0\n"
            + ibias_inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12\n"
            + "save vref Vibias:p\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=temp start={_fmt(cfg.sweep.temp_start_c)} "
            + f"stop={_fmt(cfg.sweep.temp_stop_c)} lin={max(int(cfg.sweep.temp_points) - 1, 1)}\n"
        )

    if bench == "line_reg":
        v_start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
        v_stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
        return (
            header
            + f"parameters vdd_sweep={_fmt(cfg.vdd_nom_v)}\n"
            + "Vdd (vdd 0) vsource dc=vdd_sweep\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12\n"
            + "save vref\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=vdd_sweep start={_fmt(v_start)} stop={_fmt(v_stop)} "
            + f"lin={max(int(cfg.sweep.vdd_points) - 1, 1)}\n"
        )

    if bench == "load_reg":
        return (
            header
            + "parameters iload_sweep=0\n"
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + inst
            + "\n"
            + "Iload (vref 0) isource dc=iload_sweep\n"
            + "save vref\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=iload_sweep start=0 stop={_fmt(cfg.sweep.i_load_max_a)} "
            + f"lin={max(int(cfg.sweep.i_load_points) - 1, 1)}\n"
        )

    if bench == "dropout_sweep":
        v_start = cfg.sweep.vdd_dropout_start_v
        v_stop = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_stop_scale
        return (
            header
            + f"parameters vdd_sweep={_fmt(cfg.vdd_nom_v)}\n"
            + "Vdd (vdd 0) vsource dc=vdd_sweep\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12\n"
            + "save vref\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=vdd_sweep start={_fmt(v_start)} stop={_fmt(v_stop)} "
            + f"lin={max(int(cfg.sweep.vdd_dropout_points) - 1, 1)}\n"
        )

    if bench == "psrr":
        vdd_op = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(vdd_op)} mag=1.0\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12\n"
            + "save vref\n"
            + "saveOptions options save=selected\n"
            + f"ac1 ac start={_fmt(cfg.sweep.f_start_hz)} stop={_fmt(cfg.sweep.f_stop_hz)} "
            + f"dec={int(cfg.sweep.points_per_decade)}\n"
        )

    if bench == "noise":
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12 isnoisy=no\n"
            + f"noise1 (vref 0) noise start={_fmt(cfg.sweep.f_start_hz)} "
            + f"stop={_fmt(cfg.sweep.f_stop_hz)} dec={int(cfg.sweep.points_per_decade)}\n"
        )

    if bench == "startup":
        t_stop = cfg.sweep.startup_duration_s
        t_maxstep = t_stop / max(cfg.sweep.startup_points - 1, 1)
        t_rel = cfg.sweep.por_release_s
        t_rel_end = t_rel + cfg.sweep.por_fall_s
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Vpor (por 0) vsource type=pwl wave=[0 {_fmt(cfg.vdd_nom_v)} "
            + f"{_fmt(t_rel)} {_fmt(cfg.vdd_nom_v)} {_fmt(t_rel_end)} 0]\n"
            + inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12\n"
            + "save vref\n"
            + "saveOptions options save=selected\n"
            + f"tran1 tran stop={_fmt(t_stop)} maxstep={_fmt(t_maxstep)} errpreset=moderate\n"
        )

    if bench == "trim_sweep":
        max_code = (1 << cfg.trim_bits) - 1
        trim_inst = (
            "I_bgr (vref vdd 0 en por) configurable_bgr\n"
            + _instance_param_block(cfg, trim_code_expr="trim_code_sweep")
        )
        return (
            header
            + f"parameters trim_code_sweep={int(cfg.trim_center_code)}\n"
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + "Vpor (por 0) vsource dc=0\n"
            + trim_inst
            + "\n"
            + "Rload (vref 0) resistor r=1e12\n"
            + "save vref\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=trim_code_sweep start=0 stop={max_code} step=1\n"
        )

    if bench == "stability":
        loop_inst = "\n".join(
            [
                "I_loop (vret vinj 0) configurable_bgr_loop",
                f"+ LOOP_GAIN_DC_DB={_fmt(cfg.loop_gain_dc_db)}",
                f"+ LOOP_P1_HZ={_fmt(cfg.loop_p1_hz)}",
                f"+ LOOP_P2_HZ={_fmt(cfg.loop_p2_hz)}",
                f"+ LOOP_P3_HZ={_fmt(cfg.loop_p3_hz)}",
                f"+ LOOP_Z1_HZ={_fmt(cfg.loop_z1_hz)}",
            ]
        )
        return (
            header
            + "Vinj (vinj 0) vsource dc=0 mag=1.0\n"
            + loop_inst
            + "\n"
            + "Rload (vret 0) resistor r=1e12\n"
            + "save vret\n"
            + "saveOptions options save=selected\n"
            + f"ac1 ac start={_fmt(cfg.sweep.stability_f_start_hz)} "
            + f"stop={_fmt(cfg.sweep.stability_f_stop_hz)} "
            + f"dec={int(cfg.sweep.stability_points_per_decade)}\n"
        )

    raise ValueError(f"Unsupported Spectre bench: {bench}")


def render_deadlock_escape_spectre_deck(
    cfg: BgrConfig,
    *,
    t_por_release_s: float,
    t_brownout_start_s: float,
    t_brownout_end_s: float,
    t_stop_s: float,
    va_path: Path | None = None,
) -> str:
    """Render a Spectre POR deadlock-escape and brownout recovery transient deck."""
    va = veriloga_source_path() if va_path is None else va_path.resolve()
    t_fall = cfg.sweep.por_fall_s
    t_maxstep = t_stop_s / 1800.0
    vdd = _fmt(cfg.vdd_nom_v)
    inst = f"I_bgr (vref vdd 0 en por) configurable_bgr\n{_instance_param_block(cfg)}"
    return (
        "// configurable_bgr Spectre POR deadlock escape & brownout recovery\n"
        "simulator lang=spectre\n"
        "global 0\n"
        f'ahdl_include "{va}"\n'
        f"opts options temp={_fmt(cfg.t0_c)} tnom={_fmt(cfg.t0_c)} iabstol=1e-15\n"
        f"Vdd (vdd 0) vsource dc={vdd}\n"
        f"Ven (en 0) vsource dc={vdd}\n"
        f"Vpor (por 0) vsource type=pwl wave=[0 {vdd} {_fmt(t_por_release_s)} {vdd} "
        f"{_fmt(t_por_release_s + t_fall)} 0 {_fmt(t_brownout_start_s)} 0 "
        f"{_fmt(t_brownout_start_s + t_fall)} {vdd} {_fmt(t_brownout_end_s)} {vdd} "
        f"{_fmt(t_brownout_end_s + t_fall)} 0]\n"
        f"{inst}\n"
        "save vref Vdd:p\n"
        "saveOptions options save=selected\n"
        f"tran1 tran stop={_fmt(t_stop_s)} maxstep={_fmt(t_maxstep)} errpreset=moderate\n"
    )


def render_mismatch_spectre_deck(
    cfg: BgrConfig,
    draws: list[MismatchDraw],
    trim_codes: list[int],
    *,
    va_path: Path | None = None,
) -> str:
    """Render a parallel-bank Spectre DC operating-point deck for Monte Carlo mismatch."""
    va = veriloga_source_path() if va_path is None else va_path.resolve()
    lines = [
        "// configurable_bgr Spectre parallel-bank Monte Carlo mismatch operating point",
        "simulator lang=spectre",
        "global 0",
        f'ahdl_include "{va}"',
        f"opts options temp={_fmt(cfg.t0_c)} tnom={_fmt(cfg.t0_c)}",
        f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}",
        f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}",
        "Vpor (por 0) vsource dc=0",
    ]
    center_cfg = replace(cfg, trim_code=cfg.trim_center_code)
    lines.append(
        f"I_nom (vref_nom vdd 0 en por) configurable_bgr\n{_instance_param_block(center_cfg)}\n"
        "Rload_nom (vref_nom 0) resistor r=1e12"
    )
    save_nodes = ["vref_nom"]
    for draw, code in zip(draws, trim_codes, strict=True):
        s_cfg = apply_mismatch_draw(cfg, draw, trim_code=int(code))
        node = f"vref_s{draw.sample_idx}"
        save_nodes.append(node)
        lines.append(
            f"I_s{draw.sample_idx} ({node} vdd 0 en por) configurable_bgr\n"
            f"{_instance_param_block(s_cfg)}\n"
            f"Rload_s{draw.sample_idx} ({node} 0) resistor r=1e12"
        )
    for start in range(0, len(save_nodes), 8):
        lines.append("save " + " ".join(save_nodes[start : start + 8]))
    lines.append("saveOptions options save=selected")
    lines.append("dc1 dc")
    return "\n".join(lines) + "\n"


def _resolve_psf_file(raw_dir: Path, candidates: tuple[str, ...]) -> Path:
    """Locate the PSFASCII output file inside ``raw_dir``."""
    for name in candidates:
        path = raw_dir / name
        if path.is_file():
            return path
    for ext in (".dc", ".ac", ".noise", ".tran"):
        found = sorted(raw_dir.glob(f"*{ext}"))
        if found:
            return found[0]
    raise FileNotFoundError(f"No PSFASCII data file found in {raw_dir}")


def run_spectre_deck(
    deck: str,
    *,
    work_dir: Path,
    stem: str,
    timeout_s: float = DEFAULT_SPECTRE_TIMEOUT_S,
) -> tuple[Path, Path]:
    """Execute Spectre in a per-run isolated directory and clean only its own ``ahdlSimDB``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    netlist_path = work_dir / f"{stem}.scs"
    raw_dir = work_dir / f"{stem}.raw"
    log_path = work_dir / f"{stem}.log"
    run_dir = work_dir / f".run_{stem}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_scs = run_dir / f"{stem}.scs"
    run_raw = run_dir / f"{stem}.raw"
    run_log = run_dir / f"{stem}.log"
    run_scs.write_text(deck, encoding="utf-8")
    netlist_path.write_text(deck, encoding="utf-8")

    exe = find_spectre_executable()
    try:
        completed = subprocess.run(
            [
                exe,
                run_scs.name,
                "+mt=1",
                "-format",
                "psfascii",
                "-raw",
                run_raw.name,
                "+log",
                run_log.name,
            ],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=_spectre_env(),
        )
        if run_log.is_file():
            shutil.copy2(run_log, log_path)
        if run_raw.is_dir():
            if raw_dir.exists():
                shutil.rmtree(raw_dir, ignore_errors=True)
            shutil.move(str(run_raw), str(raw_dir))
    finally:
        cleanup_ahdl_sim_db(run_dir)
        shutil.rmtree(run_dir, ignore_errors=True)

    if completed.returncode != 0:
        raise RuntimeError(f"Spectre exited with code {completed.returncode}; see {log_path}")
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Spectre did not produce {raw_dir}; see {log_path}")
    return raw_dir, log_path


def simulate_temp_sweep_spectre(cfg: BgrConfig, output_dir: Path) -> TempSweepResult:
    """Run Spectre Verilog-A DC temperature sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="temp_sweep")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="temp_sweep")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    temp_c, vref_v = extract_psf_real_trace(psf, sweep_key="temp", signal_key="vref")
    return build_temp_sweep_result(cfg, temp_c, vref_v, source="spectre")


def simulate_line_reg_spectre(cfg: BgrConfig, output_dir: Path) -> LineRegResult:
    """Run Spectre Verilog-A DC line regulation sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="line_reg")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="line_reg")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    vdd_v, vref_v = extract_psf_real_trace(psf, sweep_key="vdd_sweep", signal_key="vref")
    return build_line_reg_result(cfg, vdd_v, vref_v, source="spectre")


def simulate_load_reg_spectre(cfg: BgrConfig, output_dir: Path) -> LoadRegResult:
    """Run Spectre Verilog-A DC load regulation sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="load_reg")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="load_reg")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    iload_a, vref_v = extract_psf_real_trace(psf, sweep_key="iload_sweep", signal_key="vref")
    return build_load_reg_result(cfg, iload_a, vref_v, source="spectre")


def simulate_dropout_spectre(cfg: BgrConfig, output_dir: Path) -> DropoutResult:
    """Run Spectre Verilog-A DC smooth dropout sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="dropout_sweep")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="dropout_sweep")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    vdd_v, vref_v = extract_psf_real_trace(psf, sweep_key="vdd_sweep", signal_key="vref")
    return build_dropout_result(cfg, vdd_v, vref_v, source="spectre")


def simulate_psrr_spectre(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
) -> PsrrSimulationResult:
    """Run Spectre Verilog-A AC PSRR sweep and parse ``ac1.ac``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="psrr", vdd_v=vdd_v, temp_c=temp_c)
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="psrr")
    psf = _resolve_psf_file(raw_dir, ("ac1.ac",))
    freq_hz, vref_ac = extract_psf_complex_trace(psf, sweep_key="freq", signal_key="vref")
    return build_psrr_result(freq_hz, psrr_db_from_transfer(vref_ac), source="spectre")


def simulate_noise_spectre(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    temp_c: float | None = None,
) -> NoiseSimulationResult:
    """Run Spectre Verilog-A noise sweep and parse ``noise1.noise``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="noise", temp_c=temp_c)
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="noise")
    psf = _resolve_psf_file(raw_dir, ("noise1.noise", "noise1.noi"))
    freq_hz, en = extract_psf_real_trace(psf, sweep_key="freq", signal_key="out")
    if not cfg.noise.enabled:
        en = np.zeros_like(en)
    has_hf_rolloff = cfg.noise.is_physical or cfg.noise.en_lp_pole_hz > 0.0
    breakdown = resolve_physical_noise(cfg, temp_c=temp_c) if cfg.noise.is_physical else None
    lp_pole = cfg.noise.en_lp_pole_hz if cfg.noise.en_lp_pole_hz > 0.0 else None
    return build_noise_result(
        freq_hz,
        en,
        source="spectre",
        has_hf_rolloff=has_hf_rolloff,
        breakdown=breakdown,
        hf_pole_hz=lp_pole,
    )


def simulate_startup_spectre(cfg: BgrConfig, output_dir: Path) -> StartupResult:
    """Run Spectre Verilog-A POR-gated transient startup and parse ``tran1.tran``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="startup")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="startup")
    psf = _resolve_psf_file(raw_dir, ("tran1.tran.tran", "tran1.tran"))
    time_s, vref_v = extract_psf_real_trace(psf, sweep_key="time", signal_key="vref")
    return build_startup_result(cfg, time_s, vref_v, source="spectre")


def simulate_por_deadlock_escape_spectre(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    t_por_release_s: float | None = None,
    t_brownout_start_s: float = 380.0e-6,
    t_brownout_end_s: float = 520.0e-6,
    t_stop_s: float = 900.0e-6,
) -> DeadlockEscapeResult:
    """Run Spectre Verilog-A POR deadlock-escape and brownout recovery transient."""
    work_dir = output_dir / "logs" / "spectre"
    t_rel = cfg.sweep.por_release_s if t_por_release_s is None else float(t_por_release_s)
    deck = render_deadlock_escape_spectre_deck(
        cfg,
        t_por_release_s=t_rel,
        t_brownout_start_s=t_brownout_start_s,
        t_brownout_end_s=t_brownout_end_s,
        t_stop_s=t_stop_s,
    )
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="deadlock_escape")
    psf = _resolve_psf_file(raw_dir, ("tran1.tran.tran", "tran1.tran"))
    data = parse_psfascii(psf)
    for required in ("time", "vref", "Vdd:p"):
        if required not in data:
            raise KeyError(
                f"signal key '{required}' not in PSFASCII keys {sorted(data)} ({psf})"
            )
    time_s = np.asarray([float(np.real(v)) for v in data["time"]], dtype=np.float64)
    vref_v = np.asarray([float(np.real(v)) for v in data["vref"]], dtype=np.float64)
    idd_a = -np.asarray([float(np.real(v)) for v in data["Vdd:p"]], dtype=np.float64)
    return build_deadlock_escape_result(
        cfg,
        time_s,
        vref_v,
        idd_a,
        t_por_release_s=t_rel,
        t_brownout_start_s=t_brownout_start_s,
        t_brownout_end_s=t_brownout_end_s,
        source="spectre",
    )


def simulate_trim_sweep_spectre(cfg: BgrConfig, output_dir: Path) -> TrimSweepResult:
    """Run Spectre Verilog-A 7-bit R3out trim DC sweep in 1 call and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="trim_sweep")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="trim_sweep")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    codes, vref_v = extract_psf_real_trace(psf, sweep_key="trim_code_sweep", signal_key="vref")
    return build_trim_result(cfg, codes, vref_v, source="spectre")


def simulate_stability_spectre(cfg: BgrConfig, output_dir: Path) -> StabilityResult:
    """Run Spectre Verilog-A AC open-loop stability sweep and parse ``ac1.ac``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="stability")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="stability")
    psf = _resolve_psf_file(raw_dir, ("ac1.ac",))
    freq_hz, vret_ac = extract_psf_complex_trace(psf, sweep_key="freq", signal_key="vret")
    return build_stability_result(freq_hz, return_ratio_from_measured(vret_ac), source="spectre")


def simulate_ibias_sweep_spectre(cfg: BgrConfig, output_dir: Path) -> IbiasSweepResult:
    """Run Spectre Verilog-A 6-pin ``configurable_bgr_ibias`` sweep for ``Vref`` & ``IBIAS``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="ibias_sweep")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="ibias_sweep")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    data = parse_psfascii(psf)
    for required in ("temp", "vref", "Vibias:p"):
        if required not in data:
            raise KeyError(
                f"signal key '{required}' not in PSFASCII keys {sorted(data)} ({psf})"
            )
    temp_c = np.asarray([float(np.real(v)) for v in data["temp"]], dtype=np.float64)
    vref_v = np.asarray([float(np.real(v)) for v in data["vref"]], dtype=np.float64)
    ibias_a = -np.asarray([float(np.real(v)) for v in data["Vibias:p"]], dtype=np.float64)
    return build_ibias_sweep_result(cfg, temp_c, ibias_a, vref_v, source="spectre")


def simulate_mismatch_spectre(
    cfg: BgrConfig,
    output_dir: Path,
    *,
    n_samples: int | None = None,
    seed: int | None = None,
) -> MismatchResult:
    """Run 2-pass Spectre Verilog-A Monte Carlo mismatch (untrimmed -> 7-bit trim -> trimmed)."""
    work_dir = output_dir / "logs" / "spectre"
    rng_seed = cfg.sweep.mismatch_seed if seed is None else int(seed)
    draws = generate_mismatch_draws(cfg, n_samples=n_samples, seed=rng_seed)
    center_code = cfg.trim_center_code

    # Pass 1: untrimmed DC op across parallel bank
    deck_u = render_mismatch_spectre_deck(cfg, draws, [center_code] * len(draws))
    raw_u, _ = run_spectre_deck(deck_u, work_dir=work_dir, stem="mismatch_untrimmed")
    psf_u = _resolve_psf_file(raw_u, ("dc1.dc",))
    data_u = parse_psfascii(psf_u)
    v_target = float(np.real(data_u["vref_nom"][0]))
    v_untrimmed = np.array(
        [float(np.real(data_u[f"vref_s{d.sample_idx}"][0])) for d in draws],
        dtype=np.float64,
    )

    # Select optimal integer 7-bit trim codes directly from Spectre untrimmed outputs
    opt_codes = [select_optimal_trim_code(cfg, float(vu), v_target) for vu in v_untrimmed]

    # Pass 2: trimmed DC op across parallel bank
    deck_t = render_mismatch_spectre_deck(cfg, draws, opt_codes)
    raw_t, _ = run_spectre_deck(deck_t, work_dir=work_dir, stem="mismatch_trimmed")
    psf_t = _resolve_psf_file(raw_t, ("dc1.dc",))
    data_t = parse_psfascii(psf_t)
    v_trimmed = np.array(
        [float(np.real(data_t[f"vref_s{d.sample_idx}"][0])) for d in draws],
        dtype=np.float64,
    )

    return build_mismatch_result(
        cfg,
        draws,
        v_untrimmed,
        np.asarray(opt_codes, dtype=np.float64),
        v_trimmed,
        vref_target_v=v_target,
        seed=rng_seed,
        source="spectre",
    )
