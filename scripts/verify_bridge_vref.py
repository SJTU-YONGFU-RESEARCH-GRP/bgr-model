#!/usr/bin/env python3
"""Verify bidirectional bridge_vref parity against live voltage-reference-model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bgr_model.bridge_verify import (
    DEFAULT_PRESETS,
    run_bridge_verification,
    vref_model_available,
)
from bgr_model.bridge_vref import DEFAULT_VREF_MODEL_SRC, MAX_VREF_TC_ORDER


def main() -> int:
    """CLI entry point for bidirectional bridge_vref verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--presets",
        type=str,
        default=",".join(DEFAULT_PRESETS),
        help="Comma-separated presets to verify (default: kuijk,banba,brokaw).",
    )
    parser.add_argument(
        "--poly-order",
        type=int,
        default=MAX_VREF_TC_ORDER,
        help="Polynomial order passed to to_vref_config (default: 6).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "bridge_verify",
        help="Destination directory for reports, JSON, and overlay SVGs.",
    )
    parser.add_argument(
        "--vref-model-src",
        type=Path,
        default=DEFAULT_VREF_MODEL_SRC,
        help="Read-only path to sibling voltage-reference-model/src.",
    )
    parser.add_argument(
        "--skip-spectre",
        action="store_true",
        help="Skip Cadence Spectre Verilog-A parity (configurable_bgr.va vs configurable_vref.va).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip standalone overlay SVG generation.",
    )
    args = parser.parse_args()

    if not vref_model_available(args.vref_model_src):
        print(
            f"ERROR: sibling vref_model not found at {args.vref_model_src}",
            file=sys.stderr,
        )
        return 2

    presets = tuple(p.strip().lower() for p in args.presets.split(",") if p.strip())
    results, json_path, md_path, plot_paths = run_bridge_verification(
        args.output_dir,
        presets=presets,
        poly_order=args.poly_order,
        run_spectre=not args.skip_spectre,
        generate_plots=not args.no_plots,
        vref_model_src=args.vref_model_src,
    )

    overall = all(r.passed for r in results)
    for res in results:
        pb = res.python_benches
        sp_info = ""
        if res.spectre_benches:
            st = res.spectre_benches["spectre_temp"].metrics["max_abs_err_v"]
            sp = res.spectre_benches["spectre_psrr"].metrics["max_abs_err_db"]
            sp_info = f" | sp_temp={st:.3e} V | sp_psrr={sp:.4f} dB"
        print(
            f"[{res.preset}] temp={pb['temp'].metrics['max_abs_err_v']:.3e} V | "
            f"line={pb['line'].metrics['max_abs_err_v']:.3e} V | "
            f"load={pb['load'].metrics['max_abs_err_v']:.3e} V | "
            f"do_knee={pb['dropout'].metrics['max_abs_err_above_headroom_v']*1e3:.2f} mV | "
            f"psrr={pb['psrr'].metrics['max_abs_err_db']:.3e} dB | "
            f"noise_rel={pb['noise'].metrics['max_rel_err']:.3e} | "
            f"startup={pb['startup'].metrics['max_abs_err_por_aligned_v']:.3e} V"
            f"{sp_info} | {'PASS' if res.passed else 'FAIL'}"
        )
    print(f"Summary JSON : {json_path}")
    print(f"Report MD    : {md_path}")
    print(f"Overlay SVGs : {len(plot_paths)} files")
    print(f"Overall      : {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
