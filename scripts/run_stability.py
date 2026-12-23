#!/usr/bin/env python3
"""Run bandgap feedback loop stability bench (loop gain, UGF, PM, GM, unwrapped phase)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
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
from bgr_model.metrics import stability_metrics
from bgr_model.ngspice_engine import NgspiceNotFoundError, simulate_stability_ngspice
from bgr_model.spectre_engine import SpectreNotFoundError, simulate_stability_spectre
from bgr_model.stability import plot_stability_gain, plot_stability_phase, simulate_stability


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_bgr_args(parser)
    add_noise_args(parser)
    add_simulator_args(parser)
    add_output_args(parser)
    parser.add_argument("--loop-gain-dc-db", type=float, default=None, help="DC loop gain (dB).")
    parser.add_argument("--loop-p1-hz", type=float, default=None, help="Dominant pole f_p1 (Hz).")
    parser.add_argument("--loop-p2-hz", type=float, default=None, help="2nd pole f_p2 (Hz).")
    parser.add_argument("--loop-p3-hz", type=float, default=None, help="3rd pole f_p3 (Hz).")
    parser.add_argument("--loop-z1-hz", type=float, default=None, help="LHP zero f_z1 (Hz).")
    args = parser.parse_args()
    cfg = build_bgr_config(args)
    loop_updates = {
        k: getattr(args, k)
        for k in ("loop_gain_dc_db", "loop_p1_hz", "loop_p2_hz", "loop_p3_hz", "loop_z1_hz")
        if getattr(args, k) is not None
    }
    if loop_updates:
        cfg = replace(cfg, **loop_updates)

    try:
        run_bench(
            cfg,
            simulator=args.simulator,
            output_dir=Path(args.output_dir),
            section="stability",
            report_title="Feedback Loop Stability (Gain / UGF / PM / GM)",
            report_stem="stability_gain",
            report_name="STABILITY_REPORT.md",
            simulate_python=simulate_stability,
            simulate_ngspice=simulate_stability_ngspice,
            simulate_spectre=simulate_stability_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path.with_name("stability.csv"),
                {
                    "frequency_hz": result["frequency_hz"],
                    "loop_gain_db": result["loop_gain_db"],
                    "phase_deg": result["phase_deg"],
                },
            ),
            plot_fn=plot_stability_gain,
            metrics_fn=stability_metrics,
            extra_plots=(
                (
                    "stability_phase.svg",
                    "Feedback Loop Unwrapped Phase (T = -Vret/Vinj)",
                    plot_stability_phase,
                ),
            ),
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
