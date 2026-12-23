"""Temperature coefficient sweeps (Tsividis VBE curvature + resistor TC)."""

from __future__ import annotations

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


class TempSweepResult(TypedDict):
    """Temperature sweep simulation bundle."""

    temp_c: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    vref_t0_line_v: NDArray[np.float64]
    vref_at_t0_v: float
    tc_box_ppm_per_k: float
    curvature_span_v: float
    vref_min_v: float
    vref_max_v: float
    source: str


def build_temp_sweep_result(
    cfg: BgrConfig,
    temp_c: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    source: str,
) -> TempSweepResult:
    """Compute scalar temperature metrics from simulated ``(temp_c, vref_v)`` arrays."""
    t = np.asarray(temp_c, dtype=np.float64)
    v = np.asarray(vref_v, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    v = v[order]
    v_at_t0 = float(np.interp(cfg.t0_c, t, v))
    v_min = float(np.min(v))
    v_max = float(np.max(v))
    span = v_max - v_min
    v_mean = float(np.mean(v))
    t_span = float(t[-1] - t[0])
    tc_box = (1.0e6 * span / (v_mean * t_span)) if (v_mean > 0.0 and t_span > 0.0) else 0.0
    return TempSweepResult(
        temp_c=t,
        vref_v=v,
        vref_t0_line_v=np.full_like(v, v_at_t0),
        vref_at_t0_v=v_at_t0,
        tc_box_ppm_per_k=tc_box,
        curvature_span_v=span,
        vref_min_v=v_min,
        vref_max_v=v_max,
        source=source,
    )


def simulate_temp_sweep(cfg: BgrConfig) -> TempSweepResult:
    """Simulate bandgap output voltage vs temperature in Python."""
    temp_c = np.linspace(
        cfg.sweep.temp_start_c,
        cfg.sweep.temp_stop_c,
        cfg.sweep.temp_points,
        dtype=np.float64,
    )
    vref_v = np.array([dc_vref(cfg, temp_c=float(t)) for t in temp_c], dtype=np.float64)
    return build_temp_sweep_result(cfg, temp_c, vref_v, source="python")


def plot_temp_sweep(result: TempSweepResult, path: Path) -> Path:
    """Plot Vref vs temperature (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["temp_c"],
        result["vref_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vref(T)",
    )
    ax.plot(
        result["temp_c"],
        result["vref_t0_line_v"],
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label="Vref(T0)",
    )
    ax.set_xlabel("Temperature (°C)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref (V)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Reference vs Temperature", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
