#!/usr/bin/env python3
"""Run smooth dropout voltage bench for the bandgap reference."""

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
from bgr_model.dropout import plot_dropout, simulate_dropout
from bgr_model.io import write_csv
from bgr_model.metrics import dropout_metrics
from bgr_model.ngspice_engine import NgspiceNotFoundError, simulate_dropout_ngspice
from bgr_model.spectre_engine import SpectreNotFoundError, simulate_dropout_spectre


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
            section="dropout",
            report_title="Smooth Dropout Characterization",
            report_stem="dropout_sweep",
            report_name="DROPOUT_REPORT.md",
            simulate_python=simulate_dropout,
            simulate_ngspice=simulate_dropout_ngspice,
            simulate_spectre=simulate_dropout_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {"vdd_v": result["vdd_v"], "vref_v": result["vref_v"]},
            ),
            plot_fn=plot_dropout,
            metrics_fn=dropout_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
