"""Matplotlib styling aligned with /dev-plot (1 figure/file, blue-red-purple-orange-green)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGSIZE = (11.0, 5.0)

# /dev-plot mandatory color sequence: Blue -> Red -> Purple -> Orange -> Green
COLOR_SEQUENCE: tuple[str, ...] = (
    "#0033cc",  # Blue
    "#cc0000",  # Red
    "#7f3fbf",  # Purple
    "#e67300",  # Orange
    "#008000",  # Green
)

LINE_COLORS = {
    "primary": COLOR_SEQUENCE[0],
    "secondary": COLOR_SEQUENCE[1],
    "tertiary": COLOR_SEQUENCE[2],
    "quaternary": COLOR_SEQUENCE[3],
    "quinary": COLOR_SEQUENCE[4],
    "python": COLOR_SEQUENCE[0],
    "ngspice": COLOR_SEQUENCE[1],
    "spectre": COLOR_SEQUENCE[2],
}

LINEWIDTH_MAIN = 4.0
LINEWIDTH_SECONDARY = 3.0
GRID_ALPHA = 0.35
GRID_LINEWIDTH = 1.1
TITLE_SIZE = 17
LABEL_SIZE = 13
TICK_SIZE = 10
SPINE_WIDTH = 2.0


def apply_rcparams() -> None:
    """Set global typography once per process."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"


def apply_style(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    """Apply consistent axis styling to a single axes."""
    if grid_axis is None:
        ax.grid(True, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    else:
        ax.grid(True, which="both", axis=grid_axis, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
