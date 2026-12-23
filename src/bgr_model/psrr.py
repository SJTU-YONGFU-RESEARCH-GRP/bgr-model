"""AC power-supply rejection ratio (PSRR) characterization."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig
from bgr_model.core import line_transfer, log_frequency_sweep
from bgr_model.plot_style import (
    FIGSIZE,
    LABEL_SIZE,
    LINE_COLORS,
    LINEWIDTH_MAIN,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)


class PsrrSimulationResult(TypedDict):
    """PSRR simulation bundle."""

    frequency_hz: NDArray[np.float64]
    psrr_db: NDArray[np.float64]
    psrr_dc_db: float
    psrr_1khz_db: float
    psrr_1mhz_db: float
    psrr_min_db: float
    source: str


def psrr_db_from_transfer(transfer: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Convert supply-to-output complex gain ``V(vref)/V(vdd)`` to PSRR in dB."""
    return (-20.0 * np.log10(np.maximum(np.abs(transfer), 1.0e-30))).astype(np.float64)


def interpolate_at_log_frequency(
    frequency_hz: NDArray[np.float64],
    values: NDArray[np.float64],
    target_hz: float,
) -> float:
    """Interpolate a frequency-domain curve in log10(f) space."""
    log_f = np.log10(np.maximum(frequency_hz, 1.0e-30))
    return float(np.interp(np.log10(max(target_hz, 1.0e-30)), log_f, values))


def build_psrr_result(
    frequency_hz: NDArray[np.float64],
    psrr_db: NDArray[np.float64],
    *,
    source: str,
) -> PsrrSimulationResult:
    """Compute scalar PSRR metrics from simulated ``(frequency_hz, psrr_db)``."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    p = np.asarray(psrr_db, dtype=np.float64)
    order = np.argsort(f)
    f = f[order]
    p = p[order]
    return PsrrSimulationResult(
        frequency_hz=f,
        psrr_db=p,
        psrr_dc_db=float(p[0]),
        psrr_1khz_db=interpolate_at_log_frequency(f, p, 1.0e3),
        psrr_1mhz_db=interpolate_at_log_frequency(f, p, 1.0e6),
        psrr_min_db=float(np.min(p)),
        source=source,
    )


def simulate_psrr(
    cfg: BgrConfig,
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
) -> PsrrSimulationResult:
    """Simulate biproper AC PSRR vs frequency in Python."""
    f = log_frequency_sweep(cfg.sweep.f_start_hz, cfg.sweep.f_stop_hz, cfg.sweep.points_per_decade)
    h = line_transfer(cfg, f, vdd_v=vdd_v, temp_c=temp_c)
    return build_psrr_result(f, psrr_db_from_transfer(h), source="python")


def plot_psrr(result: PsrrSimulationResult, path: Path) -> Path:
    """Plot PSRR vs frequency (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.semilogx(
        result["frequency_hz"],
        result["psrr_db"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="PSRR(f)",
    )
    ax.set_xlabel("Frequency (Hz)", fontsize=LABEL_SIZE)
    ax.set_ylabel("PSRR (dB)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Power-Supply Rejection Ratio", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
