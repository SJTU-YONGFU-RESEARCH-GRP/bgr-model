#!/usr/bin/env python3
"""Run AC PSRR bench for the bandgap reference."""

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
from bgr_model.metrics import psrr_metrics
from bgr_model.ngspice_engine import NgspiceNotFoundError, simulate_psrr_ngspice
from bgr_model.psrr import plot_psrr, simulate_psrr
from bgr_model.spectre_engine import SpectreNotFoundError, simulate_psrr_spectre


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
            section="psrr",
            report_title="AC Power-Supply Rejection Ratio",
            report_stem="psrr",
            report_name="PSRR_REPORT.md",
            simulate_python=simulate_psrr,
            simulate_ngspice=simulate_psrr_ngspice,
            simulate_spectre=simulate_psrr_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {"frequency_hz": result["frequency_hz"], "psrr_db": result["psrr_db"]},
            ),
            plot_fn=plot_psrr,
            metrics_fn=psrr_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
