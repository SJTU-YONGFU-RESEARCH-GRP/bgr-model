"""DC line regulation sweeps."""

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
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)


class LineRegResult(TypedDict):
    """Line regulation sweep bundle."""

    vdd_v: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    line_reg_v_per_v: float
    line_reg_ppm_per_v: float
    vref_at_vdd_nom_v: float
    source: str


def build_line_reg_result(
    cfg: BgrConfig,
    vdd_v: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    source: str,
) -> LineRegResult:
    """Compute scalar line regulation metrics from simulated ``(vdd_v, vref_v)``."""
    vdd = np.asarray(vdd_v, dtype=np.float64)
    vref = np.asarray(vref_v, dtype=np.float64)
    order = np.argsort(vdd)
    vdd = vdd[order]
    vref = vref[order]
    v_nom = float(np.interp(cfg.vdd_nom_v, vdd, vref))
    dvdd = float(vdd[-1] - vdd[0])
    dvref = float(vref[-1] - vref[0])
    line_reg = (dvref / dvdd) if abs(dvdd) > 0.0 else cfg.effective_line_reg_v_per_v
    line_reg_ppm = (1.0e6 * line_reg / v_nom) if abs(v_nom) > 0.0 else 0.0
    return LineRegResult(
        vdd_v=vdd,
        vref_v=vref,
        line_reg_v_per_v=line_reg,
        line_reg_ppm_per_v=line_reg_ppm,
        vref_at_vdd_nom_v=v_nom,
        source=source,
    )


def simulate_line_reg(cfg: BgrConfig) -> LineRegResult:
    """Sweep supply voltage around ``vdd_nom_v`` in Python."""
    vdd_start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
    vdd_stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
    vdd_v = np.linspace(vdd_start, vdd_stop, cfg.sweep.vdd_points, dtype=np.float64)
    vref_v = np.array([dc_vref(cfg, vdd_v=float(v)) for v in vdd_v], dtype=np.float64)
    return build_line_reg_result(cfg, vdd_v, vref_v, source="python")


def plot_line_reg(result: LineRegResult, path: Path) -> Path:
    """Plot Vref vs Vdd (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["vdd_v"],
        result["vref_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vref(VDD)",
    )
    ax.set_xlabel("VDD (V)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref (V)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Line Regulation", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
