"""DC load regulation sweeps."""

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


class LoadRegResult(TypedDict):
    """Load regulation sweep bundle."""

    iload_a: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    load_reg_v_per_a: float
    r_out_measured_ohm: float
    vref_no_load_v: float
    source: str


def build_load_reg_result(
    cfg: BgrConfig,
    iload_a: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    source: str,
) -> LoadRegResult:
    """Compute scalar load regulation metrics from simulated ``(iload_a, vref_v)``."""
    iload = np.asarray(iload_a, dtype=np.float64)
    vref = np.asarray(vref_v, dtype=np.float64)
    order = np.argsort(iload)
    iload = iload[order]
    vref = vref[order]
    di = float(iload[-1] - iload[0])
    dv = float(vref[0] - vref[-1])
    load_reg = (dv / di) if abs(di) > 0.0 else cfg.r_out_ohm
    return LoadRegResult(
        iload_a=iload,
        vref_v=vref,
        load_reg_v_per_a=load_reg,
        r_out_measured_ohm=load_reg,
        vref_no_load_v=float(vref[0]),
        source=source,
    )


def simulate_load_reg(cfg: BgrConfig) -> LoadRegResult:
    """Sweep DC load current sourced from ``vref`` in Python."""
    iload_a = np.linspace(0.0, cfg.sweep.i_load_max_a, cfg.sweep.i_load_points, dtype=np.float64)
    vref_v = np.array([dc_vref(cfg, iload_a=float(i)) for i in iload_a], dtype=np.float64)
    return build_load_reg_result(cfg, iload_a, vref_v, source="python")


def plot_load_reg(result: LoadRegResult, path: Path) -> Path:
    """Plot Vref vs Iload (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["iload_a"] * 1.0e3,
        result["vref_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vref(Iload)",
    )
    ax.set_xlabel("Iload (mA)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref (V)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Load Regulation", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
