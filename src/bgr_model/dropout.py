"""Smooth dropout voltage characterization."""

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


class DropoutResult(TypedDict):
    """Dropout sweep bundle."""

    vdd_v: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    vref_nominal_v: float
    vdd_dropout_v: float
    dropout_v: float
    source: str


def _interpolated_dropout_vdd(
    vdd: NDArray[np.float64],
    vref: NDArray[np.float64],
    target_v: float,
) -> float:
    """Return linearly interpolated VDD where ``vref`` crosses ``target_v`` rising."""
    for idx in range(len(vdd) - 1, 0, -1):
        if vref[idx] >= target_v and vref[idx - 1] < target_v:
            dv = float(vref[idx] - vref[idx - 1])
            if abs(dv) <= 1.0e-30:
                return float(vdd[idx])
            frac = (target_v - float(vref[idx - 1])) / dv
            return float(vdd[idx - 1] + frac * (vdd[idx] - vdd[idx - 1]))
    below = np.where(vref < target_v)[0]
    if len(below) > 0:
        return float(vdd[int(below[-1])])
    return float(vdd[0])


def build_dropout_result(
    cfg: BgrConfig,
    vdd_v: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    source: str,
    dropout_threshold_v: float | None = None,
) -> DropoutResult:
    """Compute scalar dropout metrics from simulated ``(vdd_v, vref_v)``."""
    vdd = np.asarray(vdd_v, dtype=np.float64)
    vref = np.asarray(vref_v, dtype=np.float64)
    order = np.argsort(vdd)
    vdd = vdd[order]
    vref = vref[order]
    thresh = cfg.sweep.dropout_threshold_v if dropout_threshold_v is None else dropout_threshold_v
    vref_nom = float(np.interp(cfg.vdd_nom_v, vdd, vref))
    target = vref_nom - thresh
    vdd_do = _interpolated_dropout_vdd(vdd, vref, target)
    dropout_v = max(vdd_do - vref_nom, 0.0)
    return DropoutResult(
        vdd_v=vdd,
        vref_v=vref,
        vref_nominal_v=vref_nom,
        vdd_dropout_v=vdd_do,
        dropout_v=dropout_v,
        source=source,
    )


def simulate_dropout(
    cfg: BgrConfig,
    *,
    dropout_threshold_v: float | None = None,
) -> DropoutResult:
    """Sweep VDD through the smooth dropout knee in Python."""
    vdd_start = cfg.sweep.vdd_dropout_start_v
    vdd_stop = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_stop_scale
    vdd_v = np.linspace(vdd_start, vdd_stop, cfg.sweep.vdd_dropout_points, dtype=np.float64)
    vref_v = np.array([dc_vref(cfg, vdd_v=float(v)) for v in vdd_v], dtype=np.float64)
    return build_dropout_result(
        cfg,
        vdd_v,
        vref_v,
        source="python",
        dropout_threshold_v=dropout_threshold_v,
    )


def plot_dropout(result: DropoutResult, path: Path) -> Path:
    """Plot Vref vs VDD through smooth dropout (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["vdd_v"],
        result["vref_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vref(VDD)",
    )
    ax.axvline(
        result["vdd_dropout_v"],
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label=f"VDD_dropout = {result['vdd_dropout_v']:.3f} V",
    )
    ax.set_xlabel("VDD (V)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref (V)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Smooth Dropout Characterization", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
