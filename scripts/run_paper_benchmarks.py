#!/usr/bin/env python3
"""Run the 3-paper IEEE JSSC silicon bandgap benchmark suite across engines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bgr_model.benchmarks import (
    DEFAULT_BENCHMARK_ENGINES,
    DEFAULT_BENCHMARKS_YAML,
    run_all_paper_benchmarks,
)


def main() -> int:
    """CLI entry point for the JSSC silicon benchmark suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaml",
        type=Path,
        default=DEFAULT_BENCHMARKS_YAML,
        help="Path to paper_benchmarks.yaml specification.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "benchmarks",
        help="Destination directory for reports, summary JSON, and SVG plots.",
    )
    parser.add_argument(
        "--engines",
        type=str,
        default=",".join(DEFAULT_BENCHMARK_ENGINES),
        help="Comma-separated list of engines (python,ngspice,spectre).",
    )
    parser.add_argument(
        "--papers",
        type=str,
        default="",
        help="Optional comma-separated paper IDs to run (default: all).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip standalone SVG plot generation.",
    )
    args = parser.parse_args()

    engines = tuple(e.strip().lower() for e in args.engines.split(",") if e.strip())
    paper_ids = (
        tuple(p.strip() for p in args.papers.split(",") if p.strip())
        if args.papers.strip()
        else None
    )

    results, summary_path, report_path, plot_paths = run_all_paper_benchmarks(
        args.output_dir,
        yaml_path=args.yaml,
        engines=engines,
        paper_ids=paper_ids,
        generate_plots=not args.no_plots,
    )

    overall = all(r.passed for r in results)
    for res in results:
        ref_eng = "python" if "python" in res.metrics_by_engine else res.engines_run[0]
        m = res.metrics_by_engine[ref_eng]
        print(
            f"[{res.spec.paper_id}] Vref={m['temp']['vref_at_t0_v']:.6f} V | "
            f"TC={m['temp']['tc_box_ppm_per_k']:.2f} ppm/K | "
            f"VDD_do={m['dropout']['vdd_dropout_v']:.4f} V | "
            f"curv_comp={res.spec.curvature_comp_available} | "
            f"gates={'PASS' if res.all_gates_passed else 'FAIL'} | "
            f"parity={'PASS' if res.parity_passed else 'FAIL'}"
        )
    print(f"Summary JSON : {summary_path}")
    print(f"Report MD    : {report_path}")
    print(f"SVG Plots    : {len(plot_paths)} files")
    print(f"Overall      : {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
