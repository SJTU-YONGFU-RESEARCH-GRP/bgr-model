#!/usr/bin/env python3
"""Run Monte Carlo mismatch bench (BJT area + Vos + resistors, pre vs post 7-bit trim)."""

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
from bgr_model.metrics import mismatch_metrics
from bgr_model.mismatch import plot_mismatch_hist, plot_mismatch_samples, simulate_mismatch
from bgr_model.ngspice_engine import NgspiceNotFoundError, simulate_mismatch_ngspice
from bgr_model.spectre_engine import SpectreNotFoundError, simulate_mismatch_spectre


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_bgr_args(parser)
    add_noise_args(parser)
    add_simulator_args(parser)
    add_output_args(parser)
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of Monte Carlo mismatch draws (default: 32).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic PRNG seed (default: 42).",
    )
    args = parser.parse_args()
    cfg = build_bgr_config(args)
    sweep_updates = {}
    if args.samples is not None:
        sweep_updates["mismatch_samples"] = args.samples
    if args.seed is not None:
        sweep_updates["mismatch_seed"] = args.seed
    if sweep_updates:
        cfg = replace(cfg, sweep=replace(cfg.sweep, **sweep_updates))

    try:
        run_bench(
            cfg,
            simulator=args.simulator,
            output_dir=Path(args.output_dir),
            section="mismatch",
            report_title="Monte Carlo Mismatch & 7-bit Trim Suppression",
            report_stem="mismatch_hist",
            report_name="MISMATCH_REPORT.md",
            simulate_python=simulate_mismatch,
            simulate_ngspice=simulate_mismatch_ngspice,
            simulate_spectre=simulate_mismatch_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path.with_name("mismatch_mc.csv"),
                {
                    "sample_idx": result["sample_idx"],
                    "n_area_ratio": result["n_area_ratio"],
                    "r2_over_r1": result["r2_over_r1"],
                    "out_scale": result["out_scale"],
                    "vos_v": result["vos_v"],
                    "vref_untrimmed_v": result["vref_untrimmed_v"],
                    "trim_code_opt": result["trim_code_opt"],
                    "vref_trimmed_v": result["vref_trimmed_v"],
                    "err_untrimmed_mv": result["err_untrimmed_mv"],
                    "err_trimmed_mv": result["err_trimmed_mv"],
                },
            ),
            plot_fn=plot_mismatch_hist,
            metrics_fn=mismatch_metrics,
            extra_plots=(
                (
                    "mismatch_samples.svg",
                    "Per-Sample Mismatch Suppression (Pre vs Post 7-bit Trim)",
                    plot_mismatch_samples,
                ),
            ),
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
