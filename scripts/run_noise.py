#!/usr/bin/env python3
"""Run output noise spectrum bench for the bandgap reference."""

from __future__ import annotations

import argparse
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
from bgr_model.metrics import noise_metrics
from bgr_model.ngspice_engine import NgspiceNotFoundError, simulate_noise_ngspice
from bgr_model.noise import plot_noise_spectrum, simulate_noise
from bgr_model.spectre_engine import SpectreNotFoundError, simulate_noise_spectre


def _call_with_optional_temp(
    fn: Callable[..., Any],
    *args: Any,
    temp_c: float | None,
) -> Any:
    """Invoke a noise engine function, passing ``temp_c`` only when explicitly requested."""
    if temp_c is None:
        return fn(*args)
    sig = inspect.signature(fn)
    if "temp_c" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return fn(*args, temp_c=temp_c)
    raise TypeError(f"{fn.__name__} does not accept temp_c={temp_c!r}")


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_bgr_args(parser)
    add_noise_args(parser)
    parser.add_argument(
        "--noise-temp-c",
        type=float,
        default=None,
        help="Operating temperature for noise evaluation (°C; defaults to t0_c).",
    )
    add_simulator_args(parser)
    add_output_args(parser)
    args = parser.parse_args()
    cfg = build_bgr_config(args)
    noise_temp_c = args.noise_temp_c
    try:
        run_bench(
            cfg,
            simulator=args.simulator,
            output_dir=Path(args.output_dir),
            section="noise",
            report_title="Output Noise Spectrum",
            report_stem="noise_spectrum",
            report_name="NOISE_REPORT.md",
            simulate_python=lambda c: _call_with_optional_temp(
                simulate_noise, c, temp_c=noise_temp_c
            ),
            simulate_ngspice=lambda c, out: _call_with_optional_temp(
                simulate_noise_ngspice, c, out, temp_c=noise_temp_c
            ),
            simulate_spectre=lambda c, out: _call_with_optional_temp(
                simulate_noise_spectre, c, out, temp_c=noise_temp_c
            ),
            write_csv_fn=lambda path, result: write_csv(
                path,
                {
                    "frequency_hz": result["frequency_hz"],
                    "en_v_per_sqrt_hz": result["en_v_per_sqrt_hz"],
                },
            ),
            plot_fn=lambda res, path: plot_noise_spectrum(
                res, path, cfg=cfg, temp_c=noise_temp_c
            ),
            metrics_fn=noise_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
