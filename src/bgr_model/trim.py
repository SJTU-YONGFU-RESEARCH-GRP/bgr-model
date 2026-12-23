"""7-bit passive R3out digital trim curve, step size, INL, and DNL characterization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig
from bgr_model.core import dc_vref
from bgr_model.plot_style import (
    FIGSIZE,
    LABEL_SIZE,
    LINE_COLORS,
    LINEWIDTH_MAIN,
    LINEWIDTH_SECONDARY,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)


class TrimSweepResult(TypedDict):
    """7-bit R3out trim sweep characterization bundle."""

    trim_code: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    step_mv: NDArray[np.float64]
    dnl_lsb: NDArray[np.float64]
    inl_lsb: NDArray[np.float64]
    trim_bits: int
    num_codes: int
    vref_code0_v: float
    vref_center_v: float
    vref_code_max_v: float
    trim_span_v: float
    step_mean_mv: float
    step_min_mv: float
    step_max_mv: float
    dnl_max_lsb: float
    inl_max_lsb: float
    is_monotonic: bool
    source: str


def build_trim_result(
    cfg: BgrConfig,
    trim_code: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    source: str,
) -> TrimSweepResult:
    """Compute step size, monotonicity, and endpoint INL/DNL from simulated trim sweep."""
    codes = np.asarray(trim_code, dtype=np.float64)
    vref = np.asarray(vref_v, dtype=np.float64)
    order = np.argsort(codes)
    codes = codes[order]
    vref = vref[order]
    n_codes = len(codes)
    if n_codes < 2:
        raise ValueError("trim sweep requires at least 2 codes")

    steps_v = np.diff(vref)
    steps_mv = steps_v * 1.0e3
    lsb_ideal_v = float(vref[-1] - vref[0]) / float(n_codes - 1)
    if abs(lsb_ideal_v) > 1.0e-18:
        dnl_steps = (steps_v - lsb_ideal_v) / lsb_ideal_v
        v_ideal = vref[0] + np.arange(n_codes, dtype=np.float64) * lsb_ideal_v
        inl = (vref - v_ideal) / lsb_ideal_v
    else:
        dnl_steps = np.zeros_like(steps_v)
        inl = np.zeros_like(vref)

    step_mv_padded = np.concatenate([np.array([0.0], dtype=np.float64), steps_mv])
    dnl_padded = np.concatenate([np.array([0.0], dtype=np.float64), dnl_steps])
    center_code = float(cfg.trim_center_code)
    v_center = float(np.interp(center_code, codes, vref))
    is_mono = bool(np.all(steps_v > 0.0)) if cfg.trim_span_fraction > 0.0 else True

    return TrimSweepResult(
        trim_code=codes,
        vref_v=vref,
        step_mv=step_mv_padded,
        dnl_lsb=dnl_padded,
        inl_lsb=inl,
        trim_bits=int(cfg.trim_bits),
        num_codes=n_codes,
        vref_code0_v=float(vref[0]),
        vref_center_v=v_center,
        vref_code_max_v=float(vref[-1]),
        trim_span_v=float(vref[-1] - vref[0]),
        step_mean_mv=float(np.mean(steps_mv)),
        step_min_mv=float(np.min(steps_mv)),
        step_max_mv=float(np.max(steps_mv)),
        dnl_max_lsb=float(np.max(np.abs(dnl_steps))),
        inl_max_lsb=float(np.max(np.abs(inl))),
        is_monotonic=is_mono,
        source=source,
    )


def simulate_trim_sweep(cfg: BgrConfig) -> TrimSweepResult:
    """Sweep all ``2^trim_bits`` digital ``R3out`` trim codes in Python."""
    n_codes = 1 << cfg.trim_bits
    codes = np.arange(n_codes, dtype=np.float64)
    vref = np.array(
        [dc_vref(replace(cfg, trim_code=int(c))) for c in range(n_codes)],
        dtype=np.float64,
    )
    return build_trim_result(cfg, codes, vref, source="python")


def plot_trim_sweep(result: TrimSweepResult, path: Path) -> Path:
    """Plot 7-bit R3out trim transfer curve (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    codes = result["trim_code"]
    vref = result["vref_v"]
    v_ideal = np.linspace(float(vref[0]), float(vref[-1]), len(codes))
    ax.plot(
        codes,
        vref,
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label=f"Vref(code), step={result['step_mean_mv']:.3f} mV/LSB",
    )
    ax.plot(
        codes,
        v_ideal,
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label="Endpoint ideal line",
    )
    ax.axvline(
        float(1 << (result["trim_bits"] - 1)),
        color=LINE_COLORS["tertiary"],
        lw=LINEWIDTH_SECONDARY,
        ls=":",
        label=f"Center code = {1 << (result['trim_bits'] - 1)}",
    )
    ax.set_xlabel("R3out Trim Code (LSB)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref (V)", fontsize=LABEL_SIZE)
    ax.set_title(f"{result['trim_bits']}-bit R3out Digital Trim Curve", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trim_linearity(result: TrimSweepResult, path: Path) -> Path:
    """Plot trim INL and DNL in LSB vs code (1 standalone figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    codes = result["trim_code"]
    ax.plot(
        codes,
        result["inl_lsb"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label=f"INL (max={result['inl_max_lsb']:.4f} LSB)",
    )
    ax.plot(
        codes[1:],
        result["dnl_lsb"][1:],
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label=f"DNL (max={result['dnl_max_lsb']:.4f} LSB)",
    )
    ax.axhline(0.0, color=LINE_COLORS["tertiary"], lw=1.5, ls=":")
    ax.set_xlabel("R3out Trim Code (LSB)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Linearity Error (LSB)", fontsize=LABEL_SIZE)
    ax.set_title(f"{result['trim_bits']}-bit R3out Trim INL / DNL", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
