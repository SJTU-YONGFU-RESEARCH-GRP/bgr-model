#!/usr/bin/env python3
"""Run 7-bit R3out digital trim sweep bench (curve, step size, INL, DNL)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bgr_model.bench_runner import run_bench
from bgr_model.cli_helpers import (
    add_bgr_args,
    add_noise_args,
    add_output_args,
    add_simulator_args,
    build_bgr_config,
)
from bgr_model.io import write_csv
from bgr_model.metrics import trim_metrics
from bgr_model.ngspice_engine import NgspiceNotFoundError, simulate_trim_sweep_ngspice
from bgr_model.spectre_engine import SpectreNotFoundError, simulate_trim_sweep_spectre
from bgr_model.trim import plot_trim_linearity, plot_trim_sweep, simulate_trim_sweep


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_bgr_args(parser)
    add_noise_args(parser)
    add_simulator_args(parser)
    add_output_args(parser)
    args = parser.parse_args()
    cfg = build_bgr_config(args)
    try:
        run_bench(
            cfg,
            simulator=args.simulator,
            output_dir=Path(args.output_dir),
            section="trim",
            report_title="7-bit R3out Digital Trim Characterization",
            report_stem="trim_sweep",
            report_name="TRIM_REPORT.md",
            simulate_python=simulate_trim_sweep,
            simulate_ngspice=simulate_trim_sweep_ngspice,
            simulate_spectre=simulate_trim_sweep_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {
                    "trim_code": result["trim_code"],
                    "vref_v": result["vref_v"],
                    "step_mv": result["step_mv"],
                    "dnl_lsb": result["dnl_lsb"],
                    "inl_lsb": result["inl_lsb"],
                },
            ),
            plot_fn=plot_trim_sweep,
            metrics_fn=trim_metrics,
            extra_plots=(
                ("trim_linearity.svg", "7-bit R3out Trim INL / DNL", plot_trim_linearity),
            ),
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
