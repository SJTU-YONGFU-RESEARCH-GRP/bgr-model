"""Cross-engine metric parity verification (<= 0.1% default tolerance vs Python)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ENGINES = ("python", "ngspice", "spectre")
DEFAULT_REL_TOL = 0.001
REFERENCE_ENGINE = "python"
METRICS_FILENAME = "bgr_metrics.json"

DEFAULT_METRIC_KEYS: tuple[str, ...] = (
    "temp.vref_at_t0_v",
    "temp.tc_box_ppm_per_k",
    "line.line_reg_v_per_v",
    "line.vref_at_vdd_nom_v",
    "load.load_reg_v_per_a",
    "dropout.vdd_dropout_v",
    "dropout.dropout_v",
    "psrr.psrr_dc_db",
    "psrr.psrr_1khz_db",
    "psrr.psrr_1mhz_db",
    "noise.en_white_v_per_sqrt_hz",
    "noise.flicker_corner_hz",
    "noise.integrated_noise_v",
    "startup.vref_final_v",
    "startup.t_settle_s",
    "trim.vref_center_v",
    "trim.trim_span_v",
    "trim.step_mean_mv",
    "stability.loop_gain_dc_db",
    "stability.ugf_hz",
    "stability.phase_margin_deg",
    "stability.gain_margin_db",
    "mismatch.sigma_untrimmed_mv",
    "mismatch.sigma_trimmed_mv",
)


@dataclass(frozen=True)
class CompareRow:
    """One scalar metric compared across engines against the Python reference."""

    metric: str
    reference: float
    values: dict[str, float]
    max_rel_err: float
    spread: float
    passed: bool


@dataclass(frozen=True)
class CompareResult:
    """Aggregate cross-engine parity result."""

    rows: list[CompareRow]
    passed: bool
    engines_compared: tuple[str, ...]
    missing_engines: tuple[str, ...] = ()
    missing_metrics: tuple[tuple[str, str], ...] = ()
    strict: bool = True


def within_relative_tol(
    reference: float,
    actual: float,
    *,
    rtol: float = DEFAULT_REL_TOL,
    atol: float = 1.0e-12,
) -> bool:
    """Return True if ``actual`` is within relative (or near-zero absolute) tolerance.

    Matching signed infinities (e.g. ``gain_margin_db = +inf`` when no ``-180°``
    phase crossing exists) are treated as exact agreement; finite vs infinite or
    any ``NaN`` fails.
    """
    if np.isposinf(reference) and np.isposinf(actual):
        return True
    if np.isneginf(reference) and np.isneginf(actual):
        return True
    if not np.isfinite(reference) or not np.isfinite(actual):
        return False
    if abs(reference) <= atol:
        return abs(actual - reference) <= atol
    return abs(actual - reference) / abs(reference) <= rtol


def _metric_value(metrics: dict[str, Any], key: str) -> float | None:
    node: Any = metrics
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    if node is None:
        return None
    val = float(node)
    if np.isnan(val):
        return None
    return val


def compare_engine_metrics(
    output_root: Path,
    *,
    engines: tuple[str, ...] = DEFAULT_ENGINES,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    rtol: float = DEFAULT_REL_TOL,
    strict: bool = True,
) -> CompareResult:
    """Compare bench metrics across engines vs the Python reference.

    Zero compared rows, missing reference engine, or zero candidate engines always
    return ``passed=False``. When ``strict=True`` (default), any missing requested
    engine or any missing/non-finite requested metric also fails verification.
    """
    rows: list[CompareRow] = []
    missing_metrics: list[tuple[str, str]] = []
    active = tuple(e for e in engines if (output_root / e / METRICS_FILENAME).is_file())
    missing_engines = tuple(e for e in engines if e not in active)
    candidates = tuple(e for e in active if e != REFERENCE_ENGINE)
    if REFERENCE_ENGINE not in active or not candidates:
        return CompareResult(
            rows=[],
            passed=False,
            engines_compared=active,
            missing_engines=missing_engines,
            missing_metrics=(),
            strict=strict,
        )

    loaded = {
        eng: json.loads((output_root / eng / METRICS_FILENAME).read_text(encoding="utf-8"))
        for eng in active
    }
    ref_metrics = loaded[REFERENCE_ENGINE]
    passed = True
    for key in metric_keys:
        ref_val = _metric_value(ref_metrics, key)
        if ref_val is None:
            missing_metrics.append((REFERENCE_ENGINE, key))
            for engine in candidates:
                if _metric_value(loaded[engine], key) is None:
                    missing_metrics.append((engine, key))
            continue
        values: dict[str, float] = {REFERENCE_ENGINE: ref_val}
        row_missing = False
        for engine in candidates:
            val = _metric_value(loaded[engine], key)
            if val is None:
                missing_metrics.append((engine, key))
                row_missing = True
            else:
                values[engine] = val
        if len(values) < 2:
            continue
        vals_list = list(values.values())
        if all(np.isposinf(v) for v in vals_list) or all(np.isneginf(v) for v in vals_list):
            spread = 0.0
            max_rel_err = 0.0
        elif any(not np.isfinite(v) for v in vals_list):
            spread = float("inf")
            max_rel_err = float("inf")
        else:
            spread = max(vals_list) - min(vals_list)
            ref_mag = max(abs(ref_val), 1.0e-30)
            max_rel_err = max(abs(v - ref_val) / ref_mag for v in vals_list)
        row_passed = all(within_relative_tol(ref_val, v, rtol=rtol) for v in vals_list)
        if strict and (row_missing or bool(missing_engines)):
            row_passed = False
        passed = passed and row_passed
        rows.append(
            CompareRow(
                metric=key,
                reference=ref_val,
                values=values,
                max_rel_err=max_rel_err,
                spread=spread,
                passed=row_passed,
            )
        )

    if not rows:
        passed = False
    if strict and (missing_engines or missing_metrics):
        passed = False

    return CompareResult(
        rows=rows,
        passed=passed,
        engines_compared=active,
        missing_engines=missing_engines,
        missing_metrics=tuple(missing_metrics),
        strict=strict,
    )


def format_compare_table(result: CompareResult, *, rtol: float = DEFAULT_REL_TOL) -> str:
    """Format cross-engine comparison rows as a Markdown report."""
    engines_label = ", ".join(result.engines_compared) if result.engines_compared else "(none)"
    lines = [
        "# bgr-model — three-engine parity report",
        "",
        f"- **Tolerance:** <= {rtol * 100.0:.1f}% relative vs `{REFERENCE_ENGINE}`",
        f"- **Engines:** {engines_label}",
        f"- **Strict mode:** {'on' if result.strict else 'off'}",
    ]
    if result.missing_engines:
        lines.append(f"- **Missing engines:** {', '.join(result.missing_engines)}")
    if result.missing_metrics:
        formatted = ", ".join(f"{eng}:{key}" for eng, key in result.missing_metrics)
        lines.append(f"- **Missing metrics:** {formatted}")
    lines.extend(
        [
            "",
            "| Metric | " + " | ".join(result.engines_compared) + " | Max Rel Err | Pass |",
            "| --- | " + " | ".join(["---"] * len(result.engines_compared)) + " | --- | --- |",
        ]
    )
    for row in result.rows:
        vals = " | ".join(f"{row.values.get(e, float('nan')):.6g}" for e in result.engines_compared)
        lines.append(
            f"| `{row.metric}` | {vals} | {row.max_rel_err * 100.0:.4f}% | "
            f"{'PASS' if row.passed else 'FAIL'} |"
        )
    lines.append("")
    lines.append(f"Overall: **{'PASS' if result.passed else 'FAIL'}**")
    return "\n".join(lines) + "\n"
