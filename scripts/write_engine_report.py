#!/usr/bin/env python3
"""Regenerate per-engine REPORT.md and optional root outputs/REPORT.md."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bgr_model.report import write_engine_report, write_output_root_report


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--simulator", choices=("python", "ngspice", "spectre"), required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()

    written = write_engine_report(args.output_dir, engine=args.simulator)
    if written is not None:
        print(f"Wrote {written}")
    if args.output_root is not None:
        root_written = write_output_root_report(args.output_root)
        if root_written is not None:
            print(f"Wrote {root_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
