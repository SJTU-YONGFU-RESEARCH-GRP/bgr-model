#!/usr/bin/env python3
"""Compare bgr-model scalar metrics across Python, ngspice, and Cadence Spectre."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bgr_model.compare import (
    DEFAULT_ENGINES,
    DEFAULT_REL_TOL,
    compare_engine_metrics,
    format_compare_table,
)
from bgr_model.report import write_output_root_report


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_ROOT / "outputs",
        help="Root directory with per-engine subfolders.",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=("python", "ngspice", "spectre"),
        default=list(DEFAULT_ENGINES),
        help="Explicit engines to compare (prevents mixing stale archived engines).",
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="Exit non-zero if any engine metric exceeds relative tolerance.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_REL_TOL,
        help="Relative tolerance vs Python reference (default: 0.001 = 0.1%%).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow missing engines or metrics instead of failing in strict mode.",
    )
    args = parser.parse_args()

    result = compare_engine_metrics(
        args.output_root,
        engines=tuple(args.engines),
        rtol=args.rtol,
        strict=not args.allow_missing,
    )
    report = format_compare_table(result, rtol=args.rtol)
    out_path = args.output_root / "COMPARE_REPORT.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    write_output_root_report(args.output_root)
    print(report)
    if args.check_parity and not result.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
