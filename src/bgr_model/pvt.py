"""PVT corner envelope characterization (TT/FF/SS/FS/SF x VDD scales x Temperature)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig
from bgr_model.core import dc_vref
from bgr_model.plot_style import (
    COLOR_SEQUENCE,
    FIGSIZE,
    LABEL_SIZE,
    LINEWIDTH_MAIN,
    LINEWIDTH_SECONDARY,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)


@dataclass(frozen=True)
class PvtCorner:
    """Process corner perturbation applied to a fixed drawn bandgap reference design."""

    name: str
    delta_vbe0_v: float = 0.0
    r_ratio_scale: float = 1.0
    out_scale_mult: float = 1.0
    delta_r1_tc_ppm_per_k: float = 0.0
    delta_r2_tc_ppm_per_k: float = 0.0
    delta_r3_tc_ppm_per_k: float = 0.0
    delta_vos_v: float = 0.0
    beta_scale: float = 1.0


TT_CORNER = PvtCorner(name="TT")
FF_CORNER = PvtCorner(
    name="FF",
    delta_vbe0_v=-15.0e-3,
    r_ratio_scale=0.995,
    out_scale_mult=0.998,
    delta_r1_tc_ppm_per_k=-15.0,
    delta_r2_tc_ppm_per_k=-10.0,
    delta_r3_tc_ppm_per_k=-10.0,
    delta_vos_v=0.5e-3,
    beta_scale=1.35,
)
SS_CORNER = PvtCorner(
    name="SS",
    delta_vbe0_v=15.0e-3,
    r_ratio_scale=1.005,
    out_scale_mult=1.002,
    delta_r1_tc_ppm_per_k=15.0,
    delta_r2_tc_ppm_per_k=10.0,
    delta_r3_tc_ppm_per_k=10.0,
    delta_vos_v=-0.5e-3,
    beta_scale=0.70,
)
FS_CORNER = PvtCorner(
    name="FS",
    delta_vbe0_v=-8.0e-3,
    r_ratio_scale=1.003,
    out_scale_mult=0.999,
    delta_r1_tc_ppm_per_k=-10.0,
    delta_r2_tc_ppm_per_k=10.0,
    delta_r3_tc_ppm_per_k=5.0,
    delta_vos_v=1.0e-3,
    beta_scale=1.15,
)
SF_CORNER = PvtCorner(
    name="SF",
    delta_vbe0_v=8.0e-3,
    r_ratio_scale=0.997,
    out_scale_mult=1.001,
    delta_r1_tc_ppm_per_k=10.0,
    delta_r2_tc_ppm_per_k=-10.0,
    delta_r3_tc_ppm_per_k=-5.0,
    delta_vos_v=-1.0e-3,
    beta_scale=0.85,
)

DEFAULT_PVT_CORNERS: tuple[PvtCorner, ...] = (
    TT_CORNER,
    FF_CORNER,
    SS_CORNER,
    FS_CORNER,
    SF_CORNER,
)
DEFAULT_VDD_SCALES: tuple[float, ...] = (0.9, 1.0, 1.1)


class PvtCaseResult(TypedDict):
    """Temperature sweep result for a single ``(corner, vdd_scale)`` PVT case."""

    corner: str
    vdd_scale: float
    vdd_v: float
    temp_c: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    vref_at_t0_v: float
    vref_min_v: float
    vref_max_v: float
    tc_box_ppm_per_k: float


class PvtEnvelopeResult(TypedDict):
    """Full PVT corner envelope bundle across process corners, supply rails, and temperature."""

    temp_c: NDArray[np.float64]
    vref_nom_v: float
    vref_tt_v: NDArray[np.float64]
    vref_env_min_v: NDArray[np.float64]
    vref_env_max_v: NDArray[np.float64]
    cases: list[PvtCaseResult]
    corners: tuple[str, ...]
    vdd_scales: tuple[float, ...]
    vref_min: float
    vref_max: float
    worst_tc_ppm_per_k: float
    worst_tc_case: str
    total_accuracy_pct: float
    span_pct: float
    source: str


def apply_pvt_corner(cfg: BgrConfig, corner: PvtCorner) -> BgrConfig:
    """Return a corner-perturbed :class:`BgrConfig` preserving the fabricated ``R2/R1`` ratio."""
    m0_nom = cfg.effective_r2_over_r1
    beta_new = (cfg.beta_0 * corner.beta_scale) if cfg.beta_0 > 0.0 else 0.0
    vbe0_new = cfg.vbe0_v + corner.delta_vbe0_v
    if not (0.0 < vbe0_new < cfg.vg0_v):
        raise ValueError(f"corner '{corner.name}' pushed vbe0_v={vbe0_new} outside (0, vg0_v)")
    return replace(
        cfg,
        vbe0_v=vbe0_new,
        r2_over_r1=max(m0_nom * corner.r_ratio_scale, 0.1),
        out_scale=max(cfg.out_scale * corner.out_scale_mult, 0.05),
        r1_tc_ppm_per_k=cfg.r1_tc_ppm_per_k + corner.delta_r1_tc_ppm_per_k,
        r2_tc_ppm_per_k=cfg.r2_tc_ppm_per_k + corner.delta_r2_tc_ppm_per_k,
        r3_tc_ppm_per_k=cfg.r3_tc_ppm_per_k + corner.delta_r3_tc_ppm_per_k,
        vos_v=cfg.vos_v + corner.delta_vos_v,
        beta_0=beta_new,
    )


def simulate_pvt_envelope(
    cfg: BgrConfig,
    *,
    corners: Sequence[PvtCorner] = DEFAULT_PVT_CORNERS,
    vdd_scales: Sequence[float] = DEFAULT_VDD_SCALES,
    temp_points: int | None = None,
) -> PvtEnvelopeResult:
    """Sweep process corners x VDD scales x temperature and compute worst-case Vref envelope."""
    if not corners:
        raise ValueError("corners must be non-empty")
    if not vdd_scales:
        raise ValueError("vdd_scales must be non-empty")
    n_t = cfg.sweep.temp_points if temp_points is None else int(temp_points)
    if n_t < 2:
        raise ValueError("temp_points must be >= 2")
    if cfg.sweep.temp_stop_c <= cfg.sweep.temp_start_c:
        raise ValueError("temp_stop_c must be strictly greater than temp_start_c")

    temp_c = np.linspace(
        cfg.sweep.temp_start_c,
        cfg.sweep.temp_stop_c,
        n_t,
        dtype=np.float64,
    )
    t_span = float(temp_c[-1] - temp_c[0])
    vref_nom = dc_vref(cfg, vdd_v=cfg.vdd_nom_v, temp_c=cfg.t0_c)

    cases: list[PvtCaseResult] = []
    all_traces: list[NDArray[np.float64]] = []
    vref_tt_nom: NDArray[np.float64] | None = None

    for corner in corners:
        c_cfg = apply_pvt_corner(cfg, corner)
        for scale in vdd_scales:
            vdd_val = cfg.vdd_nom_v * float(scale)
            trace = np.array(
                [dc_vref(c_cfg, vdd_v=vdd_val, temp_c=float(t)) for t in temp_c],
                dtype=np.float64,
            )
            all_traces.append(trace)
            if corner.name == "TT" and abs(float(scale) - 1.0) < 1.0e-9:
                vref_tt_nom = trace
            v_min_c = float(np.min(trace))
            v_max_c = float(np.max(trace))
            v_mean_c = float(np.mean(trace))
            v_t0_c = float(np.interp(cfg.t0_c, temp_c, trace))
            tc_box = (
                1.0e6 * (v_max_c - v_min_c) / (v_mean_c * t_span)
                if (v_mean_c > 0.0 and t_span > 0.0)
                else 0.0
            )
            cases.append(
                PvtCaseResult(
                    corner=corner.name,
                    vdd_scale=float(scale),
                    vdd_v=vdd_val,
                    temp_c=temp_c,
                    vref_v=trace,
                    vref_at_t0_v=v_t0_c,
                    vref_min_v=v_min_c,
                    vref_max_v=v_max_c,
                    tc_box_ppm_per_k=tc_box,
                )
            )

    matrix = np.vstack(all_traces)
    env_min = np.min(matrix, axis=0)
    env_max = np.max(matrix, axis=0)
    global_min = float(np.min(env_min))
    global_max = float(np.max(env_max))
    worst_case = max(cases, key=lambda c: c["tc_box_ppm_per_k"])
    worst_tc = float(worst_case["tc_box_ppm_per_k"])
    worst_label = f"{worst_case['corner']}@{worst_case['vdd_scale']:.2g}xVDD"

    max_dev = max(abs(global_max - vref_nom), abs(global_min - vref_nom))
    total_acc_pct = (100.0 * max_dev / vref_nom) if vref_nom > 0.0 else 0.0
    span_pct = (100.0 * (global_max - global_min) / vref_nom) if vref_nom > 0.0 else 0.0

    if vref_tt_nom is None:
        vref_tt_nom = np.array(
            [dc_vref(cfg, vdd_v=cfg.vdd_nom_v, temp_c=float(t)) for t in temp_c],
            dtype=np.float64,
        )

    return PvtEnvelopeResult(
        temp_c=temp_c,
        vref_nom_v=float(vref_nom),
        vref_tt_v=vref_tt_nom,
        vref_env_min_v=env_min,
        vref_env_max_v=env_max,
        cases=cases,
        corners=tuple(c.name for c in corners),
        vdd_scales=tuple(float(s) for s in vdd_scales),
        vref_min=global_min,
        vref_max=global_max,
        worst_tc_ppm_per_k=worst_tc,
        worst_tc_case=worst_label,
        total_accuracy_pct=float(total_acc_pct),
        span_pct=float(span_pct),
        source="python",
    )


def pvt_metrics(result: PvtEnvelopeResult) -> dict[str, Any]:
    """Extract scalar PVT corner envelope metrics for ``bgr_metrics.json``."""
    return {
        "vref_nom_v": result["vref_nom_v"],
        "vref_min": result["vref_min"],
        "vref_max": result["vref_max"],
        "worst_tc_ppm_per_k": result["worst_tc_ppm_per_k"],
        "worst_tc_case": result["worst_tc_case"],
        "total_accuracy_pct": result["total_accuracy_pct"],
        "span_pct": result["span_pct"],
        "num_cases": len(result["cases"]),
        "corners": list(result["corners"]),
        "vdd_scales": list(result["vdd_scales"]),
        "source": result["source"],
    }


def plot_pvt_envelope(result: PvtEnvelopeResult, path: Path) -> Path:
    """Plot standalone PVT corner envelope SVG following ``/dev-plot`` styling."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    temp_c = result["temp_c"]

    ax.fill_between(
        temp_c,
        result["vref_env_min_v"],
        result["vref_env_max_v"],
        color=COLOR_SEQUENCE[0],
        alpha=0.14,
        label=(
            f"PVT Envelope (±{result['total_accuracy_pct']:.2f}%, "
            f"worst TC {result['worst_tc_ppm_per_k']:.1f} ppm/K)"
        ),
    )

    nom_scale = min(result["vdd_scales"], key=lambda s: abs(s - 1.0))
    for idx, corner_name in enumerate(result["corners"]):
        color = COLOR_SEQUENCE[idx % len(COLOR_SEQUENCE)]
        matching = [
            c
            for c in result["cases"]
            if c["corner"] == corner_name and abs(c["vdd_scale"] - nom_scale) < 1.0e-9
        ]
        if not matching:
            continue
        case = matching[0]
        lw = LINEWIDTH_MAIN if corner_name == "TT" else LINEWIDTH_SECONDARY
        ls = "-" if corner_name == "TT" else "--"
        ax.plot(
            temp_c,
            case["vref_v"],
            color=color,
            lw=lw,
            ls=ls,
            label=f"{corner_name} @ {nom_scale:.1f}×VDD (TC {case['tc_box_ppm_per_k']:.1f} ppm/K)",
        )

    ax.set_xlabel("Temperature (°C)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref (V)", fontsize=LABEL_SIZE)
    ax.set_title(
        f"Bandgap PVT Corner Envelope ({len(result['cases'])} Cases: "
        f"±{result['total_accuracy_pct']:.2f}% Total Accuracy)",
        fontsize=TITLE_SIZE,
    )
    ax.legend(loc="best", fontsize=9)
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
