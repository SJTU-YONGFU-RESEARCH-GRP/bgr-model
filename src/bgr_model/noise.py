"""Output-referred voltage noise spectrum (NumPy 2.x trapezoid compatible)."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig, BgrNoiseConfig
from bgr_model.core import log_frequency_sweep
from bgr_model.plot_style import (
    FIGSIZE,
    LABEL_SIZE,
    LINE_COLORS,
    LINEWIDTH_MAIN,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)

# Compatible with both NumPy 2.x (np.trapezoid) and NumPy 1.26 (np.trapz)
_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


class NoiseSimulationResult(TypedDict):
    """Noise spectrum simulation bundle."""

    frequency_hz: NDArray[np.float64]
    en_v_per_sqrt_hz: NDArray[np.float64]
    en_1hz_v_per_sqrt_hz: float
    en_white_v_per_sqrt_hz: float
    flicker_corner_hz: float
    integrated_noise_v: float
    source: str


def flicker_corner_hz(noise: BgrNoiseConfig) -> float:
    """Return analytical flicker corner frequency where thermal and flicker PSDs match."""
    if noise.en_white_v_per_sqrt_hz <= 0.0 or noise.en_flicker_1hz_v_per_sqrt_hz <= 0.0:
        return 0.0
    ratio = noise.en_flicker_1hz_v_per_sqrt_hz / noise.en_white_v_per_sqrt_hz
    ef = max(noise.en_flicker_ef, 1.0e-30)
    return float(ratio ** (2.0 / ef))


def output_noise_density(
    frequency_hz: NDArray[np.float64],
    noise: BgrNoiseConfig,
) -> NDArray[np.float64]:
    """Return output-referred noise voltage density (V/sqrt(Hz))."""
    f = np.maximum(np.asarray(frequency_hz, dtype=np.float64), 1.0e-30)
    if not noise.enabled:
        return np.zeros_like(f)
    white = noise.en_white_v_per_sqrt_hz
    flicker = noise.en_flicker_1hz_v_per_sqrt_hz / (f ** (noise.en_flicker_ef / 2.0))
    psd = white**2 + flicker**2
    if noise.en_lp_pole_hz > 0.0:
        psd = psd / (1.0 + (f / noise.en_lp_pole_hz) ** 2)
    return np.sqrt(np.maximum(psd, 0.0)).astype(np.float64)


def integrate_noise_rms(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
) -> float:
    """Integrate noise density squared via NumPy ``trapezoid`` to RMS voltage (V_rms)."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    en = np.asarray(en_v_per_sqrt_hz, dtype=np.float64)
    if len(f) < 2:
        return 0.0
    power = float(_TRAPEZOID(en**2, f))
    return float(np.sqrt(max(power, 0.0)))


def _estimate_flicker_corner_from_curve(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    en_white: float,
) -> float:
    """Extract flicker corner where ``en(f) = sqrt(2) * en_white`` in log-log space."""
    if en_white <= 0.0 or len(frequency_hz) < 2:
        return 0.0
    target = np.sqrt(2.0) * en_white
    if en_v_per_sqrt_hz[0] <= target:
        return 0.0
    for idx in range(len(frequency_hz) - 1):
        y0 = float(en_v_per_sqrt_hz[idx])
        y1 = float(en_v_per_sqrt_hz[idx + 1])
        if y0 >= target >= y1 and y0 > y1 > 0.0:
            lf0 = np.log10(max(float(frequency_hz[idx]), 1.0e-30))
            lf1 = np.log10(max(float(frequency_hz[idx + 1]), 1.0e-30))
            ly0, ly1, lyt = np.log10(y0), np.log10(y1), np.log10(target)
            frac = (lyt - ly0) / (ly1 - ly0)
            return float(10.0 ** (lf0 + frac * (lf1 - lf0)))
    return 0.0


def build_noise_result(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    *,
    source: str,
) -> NoiseSimulationResult:
    """Compute scalar noise metrics from simulated ``(frequency_hz, en)`` arrays."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    en = np.asarray(en_v_per_sqrt_hz, dtype=np.float64)
    order = np.argsort(f)
    f = f[order]
    en = en[order]
    log_f = np.log10(np.maximum(f, 1.0e-30))
    en_1hz = float(np.interp(0.0, log_f, en))
    # High-frequency asymptote gives white noise floor
    en_white = float(en[-1])
    fc = _estimate_flicker_corner_from_curve(f, en, en_white)
    rms = integrate_noise_rms(f, en)
    return NoiseSimulationResult(
        frequency_hz=f,
        en_v_per_sqrt_hz=en,
        en_1hz_v_per_sqrt_hz=en_1hz,
        en_white_v_per_sqrt_hz=en_white,
        flicker_corner_hz=fc,
        integrated_noise_v=rms,
        source=source,
    )


def simulate_noise(cfg: BgrConfig) -> NoiseSimulationResult:
    """Simulate output-referred noise spectrum in Python."""
    f = log_frequency_sweep(cfg.sweep.f_start_hz, cfg.sweep.f_stop_hz, cfg.sweep.points_per_decade)
    en = output_noise_density(f, cfg.noise)
    return build_noise_result(f, en, source="python")


def plot_noise_spectrum(result: NoiseSimulationResult, path: Path) -> Path:
    """Plot output noise spectral density vs frequency (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    mask = (result["frequency_hz"] > 0.0) & (result["en_v_per_sqrt_hz"] > 0.0)
    if np.any(mask):
        ax.loglog(
            result["frequency_hz"][mask],
            result["en_v_per_sqrt_hz"][mask] * 1.0e9,
            color=LINE_COLORS["primary"],
            lw=LINEWIDTH_MAIN,
            label="Output noise",
        )
    else:
        ax.plot(
            result["frequency_hz"],
            result["en_v_per_sqrt_hz"] * 1.0e9,
            color=LINE_COLORS["primary"],
            lw=LINEWIDTH_MAIN,
            label="Output noise",
        )
    ax.set_xlabel("Frequency (Hz)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Noise Density (nV/√Hz)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap Output Noise Spectrum", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
