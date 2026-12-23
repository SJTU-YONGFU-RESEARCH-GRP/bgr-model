#!/usr/bin/env python3
"""Run PVT corner envelope bench (TT/FF/SS/FS/SF x VDD scales x Temperature)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bgr_model.bench_runner import merge_metrics_section
from bgr_model.cli_helpers import (
    add_bgr_args,
    add_noise_args,
    add_output_args,
    build_bgr_config,
)
from bgr_model.io import write_csv
from bgr_model.pvt import (
    DEFAULT_PVT_CORNERS,
    DEFAULT_VDD_SCALES,
    plot_pvt_envelope,
    pvt_metrics,
    simulate_pvt_envelope,
)
from bgr_model.report import write_bench_report


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_bgr_args(parser)
    add_noise_args(parser)
    add_output_args(parser)
    parser.add_argument(
        "--vdd-scales",
        type=float,
        nargs="+",
        default=list(DEFAULT_VDD_SCALES),
        help="Supply voltage scale factors around VDD_nom (default: 0.9 1.0 1.1).",
    )
    parser.add_argument(
        "--temp-points",
        type=int,
        default=None,
        help="Number of temperature points per PVT sweep (default: cfg.sweep.temp_points).",
    )
    args = parser.parse_args()
    cfg = build_bgr_config(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = simulate_pvt_envelope(
        cfg,
        corners=DEFAULT_PVT_CORNERS,
        vdd_scales=tuple(args.vdd_scales),
        temp_points=args.temp_points,
    )

    csv_cols = {
        "temp_c": result["temp_c"],
        "vref_tt_v": result["vref_tt_v"],
        "vref_env_min_v": result["vref_env_min_v"],
        "vref_env_max_v": result["vref_env_max_v"],
    }
    for case in result["cases"]:
        col = f"vref_{case['corner'].lower()}_{case['vdd_scale']:.2f}vdd_v".replace(".", "p")
        csv_cols[col] = case["vref_v"]
    write_csv(output_dir / "pvt_envelope.csv", csv_cols)

    svg_path = output_dir / "pvt_envelope.svg"
    plot_pvt_envelope(result, svg_path)

    metrics = pvt_metrics(result)
    merge_metrics_section(output_dir, "pvt", metrics)
    write_bench_report(
        output_dir / "PVT_REPORT.md",
        title="PVT Corner Envelope (TT/FF/SS/FS/SF x VDD x Temperature)",
        metrics=metrics,
        engine="Python macromodel",
        figures=((svg_path.name, "Bandgap PVT Corner Envelope"),),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
