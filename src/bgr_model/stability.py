"""Bandgap feedback loop stability characterization (loop gain, UGF, PM, GM, phase unwrap)."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig
from bgr_model.core import log_frequency_sweep, loop_gain_transfer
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

SIGN_CONVENTION = "return_ratio_neg_vret_over_vinj"


class StabilityResult(TypedDict):
    """Feedback loop stability simulation bundle."""

    frequency_hz: NDArray[np.float64]
    loop_gain_db: NDArray[np.float64]
    phase_deg: NDArray[np.float64]
    loop_gain_dc_db: float
    ugf_hz: float
    phase_margin_deg: float
    f_180_hz: float
    gain_margin_db: float
    is_stable: bool
    sign_convention: str
    source: str


def return_ratio_from_measured(
    vret_over_vinj: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Convert raw inverting loop transfer ``Vret/Vinj`` to positive return ratio ``T(s)``.

    Under negative-feedback break-the-loop injection, the raw returned voltage
    has an explicit inversion ``Vret/Vinj = -T(s)`` (DC phase ``±180°``).
    Applying the textbook / Spectre ``stb`` sign convention ``T(s) = -Vret/Vinj``
    places DC phase at ``0°`` so phase margin is ``PM = 180° + angle(T(j*w_UGF))``.
    """
    return (-np.asarray(vret_over_vinj, dtype=np.complex128)).astype(np.complex128)


def unwrap_phase_deg(return_ratio: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Compute continuous unwrapped phase in degrees starting near DC phase.

    Uses ``np.unwrap`` on the principal branch ``np.angle`` (in radians) so
    multi-pole loops roll continuously past ``-180°`` toward ``-270°`` without
    discontinuous ``+360°`` branch jumps.
    """
    phase_rad = np.angle(np.asarray(return_ratio, dtype=np.complex128))
    unwrapped_rad = np.unwrap(phase_rad)
    return np.degrees(unwrapped_rad).astype(np.float64)


def _log_crossing_downward(
    frequency_hz: NDArray[np.float64],
    values: NDArray[np.float64],
    threshold: float,
) -> float:
    """Return log-frequency interpolated downward crossing of ``threshold``, or ``0.0``."""
    for idx in range(len(frequency_hz) - 1):
        y0 = float(values[idx])
        y1 = float(values[idx + 1])
        if y0 >= threshold > y1 and y0 > y1:
            lf0 = np.log10(max(float(frequency_hz[idx]), 1.0e-30))
            lf1 = np.log10(max(float(frequency_hz[idx + 1]), 1.0e-30))
            frac = (y0 - threshold) / (y0 - y1)
            return float(10.0 ** (lf0 + frac * (lf1 - lf0)))
    return 0.0


def _interp_log_freq(
    frequency_hz: NDArray[np.float64],
    values: NDArray[np.float64],
    target_hz: float,
) -> float:
    """Interpolate ``values`` at ``target_hz`` in log10(frequency) space."""
    log_f = np.log10(np.maximum(frequency_hz, 1.0e-30))
    return float(np.interp(np.log10(max(target_hz, 1.0e-30)), log_f, values))


def build_stability_result(
    frequency_hz: NDArray[np.float64],
    return_ratio: NDArray[np.complex128],
    *,
    source: str,
) -> StabilityResult:
    """Extract UGF, phase margin, phase-crossover frequency, and gain margin."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    t = np.asarray(return_ratio, dtype=np.complex128)
    order = np.argsort(f)
    f = f[order]
    t = t[order]

    gain_db = (20.0 * np.log10(np.maximum(np.abs(t), 1.0e-30))).astype(np.float64)
    phase_deg = unwrap_phase_deg(t)

    ugf_hz = _log_crossing_downward(f, gain_db, 0.0)
    if ugf_hz > 0.0:
        phase_at_ugf = _interp_log_freq(f, phase_deg, ugf_hz)
        phase_margin_deg = 180.0 + phase_at_ugf
    else:
        phase_margin_deg = float("nan")

    f_180_hz = _log_crossing_downward(f, phase_deg, -180.0)
    if f_180_hz > 0.0:
        gain_at_180_db = _interp_log_freq(f, gain_db, f_180_hz)
        gain_margin_db = -gain_at_180_db
    else:
        gain_margin_db = float("inf")

    is_stable = bool(
        np.isfinite(phase_margin_deg)
        and phase_margin_deg > 0.0
        and (np.isinf(gain_margin_db) or gain_margin_db > 0.0)
    )

    return StabilityResult(
        frequency_hz=f,
        loop_gain_db=gain_db,
        phase_deg=phase_deg,
        loop_gain_dc_db=float(gain_db[0]),
        ugf_hz=ugf_hz,
        phase_margin_deg=float(phase_margin_deg),
        f_180_hz=f_180_hz,
        gain_margin_db=float(gain_margin_db),
        is_stable=is_stable,
        sign_convention=SIGN_CONVENTION,
        source=source,
    )


def simulate_stability(cfg: BgrConfig) -> StabilityResult:
    """Simulate bandgap open-loop stability in Python using explicit ``-Vret/Vinj`` convention."""
    f = log_frequency_sweep(
        cfg.sweep.stability_f_start_hz,
        cfg.sweep.stability_f_stop_hz,
        cfg.sweep.stability_points_per_decade,
    )
    # Match native SPICE/Spectre break-the-loop measurement Vret/Vinj = -T(s)
    vret_over_vinj = -loop_gain_transfer(cfg, f)
    return build_stability_result(f, return_ratio_from_measured(vret_over_vinj), source="python")


def plot_stability_gain(result: StabilityResult, path: Path) -> Path:
    """Plot loop gain magnitude |T(jw)| in dB vs frequency (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.semilogx(
        result["frequency_hz"],
        result["loop_gain_db"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label=f"|T(jω)| (DC = {result['loop_gain_dc_db']:.1f} dB)",
    )
    ax.axhline(0.0, color=LINE_COLORS["secondary"], lw=LINEWIDTH_SECONDARY, ls="--", label="0 dB")
    if result["ugf_hz"] > 0.0:
        ax.axvline(
            result["ugf_hz"],
            color=LINE_COLORS["tertiary"],
            lw=LINEWIDTH_SECONDARY,
            ls=":",
            label=f"UGF = {result['ugf_hz'] * 1.0e-6:.3f} MHz",
        )
    if result["f_180_hz"] > 0.0 and np.isfinite(result["gain_margin_db"]):
        ax.axvline(
            result["f_180_hz"],
            color=LINE_COLORS["quaternary"],
            lw=LINEWIDTH_SECONDARY,
            ls="-.",
            label=(
                f"f_180 = {result['f_180_hz'] * 1.0e-6:.2f} MHz "
                f"(GM = {result['gain_margin_db']:.1f} dB)"
            ),
        )
    ax.set_xlabel("Frequency (Hz)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Loop Gain |T(jω)| (dB)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Feedback Loop Gain Magnitude", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_stability_phase(result: StabilityResult, path: Path) -> Path:
    """Plot unwrapped loop phase ∠T(jw) in degrees vs frequency (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.semilogx(
        result["frequency_hz"],
        result["phase_deg"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Unwrapped ∠T(jω) (T = -Vret/Vinj)",
    )
    ax.axhline(
        -180.0,
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label="-180° stability boundary",
    )
    if result["ugf_hz"] > 0.0 and np.isfinite(result["phase_margin_deg"]):
        ax.axvline(
            result["ugf_hz"],
            color=LINE_COLORS["tertiary"],
            lw=LINEWIDTH_SECONDARY,
            ls=":",
            label=f"UGF (PM = {result['phase_margin_deg']:.2f}°)",
        )
    ax.set_xlabel("Frequency (Hz)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Unwrapped Phase (deg)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Feedback Loop Phase (Unwrapped)", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
