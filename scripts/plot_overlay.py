#!/usr/bin/env python3
"""Generate 3-engine (python vs ngspice vs spectre) SVG overlays following /dev-plot."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bgr_model.plot_style import (
    COLOR_SEQUENCE,
    FIGSIZE,
    LABEL_SIZE,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)

ENGINES = ("python", "ngspice", "spectre")
STYLES = (("-", 3.6, 1.0), ("--", 2.8, 0.92), (":", 2.6, 0.95))

BENCHES = [
    (
        "temp_sweep",
        "temp_sweep.csv",
        "Temperature (°C)",
        "Vref (V)",
        "BGR Temperature Sweep",
        "linear",
    ),
    ("line_reg", "line_reg.csv", "VDD (V)", "Vref (V)", "BGR Line Regulation", "linear"),
    ("load_reg", "load_reg.csv", "Iload (A)", "Vref (V)", "BGR Load Regulation", "linear"),
    ("dropout", "dropout_sweep.csv", "VDD (V)", "Vref (V)", "BGR Smooth Dropout Sweep", "linear"),
    ("psrr", "psrr.csv", "Frequency (Hz)", "PSRR (dB)", "BGR PSRR vs Frequency", "semilogx"),
    (
        "noise_spectrum",
        "noise_spectrum.csv",
        "Frequency (Hz)",
        "Noise Density (V/√Hz)",
        "BGR Output Noise Spectrum",
        "loglog",
    ),
    (
        "startup",
        "startup_waveform.csv",
        "Time (s)",
        "Vref (V)",
        "BGR POR-Gated Startup Transient",
        "linear",
        1,
    ),
    (
        "trim_sweep",
        "trim_sweep.csv",
        "Trim Code (LSB)",
        "Vref (V)",
        "BGR 7-bit R3out Digital Trim Curve",
        "linear",
        1,
    ),
    (
        "stability_gain",
        "stability.csv",
        "Frequency (Hz)",
        "Loop Gain |T(jω)| (dB)",
        "BGR Feedback Loop Gain Magnitude",
        "semilogx",
        1,
    ),
    (
        "stability_phase",
        "stability.csv",
        "Frequency (Hz)",
        "Unwrapped Phase (deg)",
        "BGR Feedback Loop Unwrapped Phase",
        "semilogx",
        2,
    ),
    (
        "mismatch_trimmed",
        "mismatch_mc.csv",
        "Monte Carlo Sample Index",
        "Post-Trim Error (mV)",
        "BGR Monte Carlo Post-Trim Error Comparison",
        "linear",
        9,
    ),
]


def _load_xy(path: Path, y_col: int = 1) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    xs: list[float] = []
    ys: list[float] = []
    with path.open(newline="", encoding="utf-8") as fp:
        reader = csv.reader(fp)
        next(reader, None)
        for row in reader:
            if len(row) > y_col:
                try:
                    xs.append(float(row[0]))
                    ys.append(float(row[y_col]))
                except ValueError:
                    continue
    if not xs:
        return None
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def generate_overlays(
    output_root: Path,
    *,
    engines: tuple[str, ...] = ENGINES,
) -> list[Path]:
    """Write one overlay SVG per bench into ``output_root/compare/``."""
    apply_rcparams()
    out_cmp = output_root / "compare"
    out_cmp.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for entry in BENCHES:
        stem, csv_name, xlabel, ylabel, title, scale = entry[:6]
        y_col = int(entry[6]) if len(entry) > 6 else 1
        fig, ax = plt.subplots(figsize=FIGSIZE)
        plotted = 0
        for idx, eng in enumerate(engines):
            xy = _load_xy(output_root / eng / csv_name, y_col=y_col)
            if xy is None:
                continue
            x, y = xy
            ls, lw, alpha = STYLES[idx]
            color = COLOR_SEQUENCE[idx]
            if scale == "semilogx":
                ax.semilogx(x, y, linestyle=ls, linewidth=lw, color=color, alpha=alpha, label=eng)
            elif scale == "loglog":
                mask = (x > 0.0) & (y > 0.0)
                if np.any(mask):
                    ax.loglog(
                        x[mask],
                        y[mask],
                        linestyle=ls,
                        linewidth=lw,
                        color=color,
                        alpha=alpha,
                        label=eng,
                    )
            else:
                ax.plot(x, y, linestyle=ls, linewidth=lw, color=color, alpha=alpha, label=eng)
            plotted += 1
        if not plotted:
            plt.close(fig)
            continue
        ax.set_title(title, fontsize=TITLE_SIZE)
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        apply_style(ax, grid_axis="both" if scale in ("semilogx", "loglog") else None)
        ax.legend(loc="best")
        out_svg = out_cmp / f"{stem}.svg"
        fig.tight_layout()
        fig.savefig(out_svg, format="svg", bbox_inches="tight")
        plt.close(fig)
        written.append(out_svg)
    return written


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=_ROOT / "outputs")
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=ENGINES,
        default=list(ENGINES),
        help="Explicit engines to overlay.",
    )
    args = parser.parse_args()
    written = generate_overlays(args.output_root, engines=tuple(args.engines))
    print(f"Generated {len(written)} overlay SVGs -> {args.output_root / 'compare'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
