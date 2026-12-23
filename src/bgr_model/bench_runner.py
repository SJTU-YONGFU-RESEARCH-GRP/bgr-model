"""Shared bench orchestration helpers for scripts/run_*.py."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bgr_model.cli_helpers import resolve_engine_label
from bgr_model.config import BgrConfig
from bgr_model.ngspice_engine import NgspiceNotFoundError
from bgr_model.report import METRICS_JSON_NAME, write_bench_report, write_metrics_json
from bgr_model.spectre_engine import SpectreNotFoundError


def merge_metrics_section(output_dir: Path, section: str, payload: dict[str, Any]) -> None:
    """Merge a bench section into ``bgr_metrics.json``."""
    path = output_dir / METRICS_JSON_NAME
    existing: dict[str, Any] = {}
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
    existing[section] = payload
    write_metrics_json(path, existing)


def run_bench(
    cfg: BgrConfig,
    *,
    simulator: str,
    output_dir: Path,
    section: str,
    report_title: str,
    report_stem: str,
    report_name: str,
    simulate_python: Callable[[BgrConfig], dict[str, Any]],
    simulate_ngspice: Callable[[BgrConfig, Path], dict[str, Any]],
    simulate_spectre: Callable[[BgrConfig, Path], dict[str, Any]],
    write_csv_fn: Callable[[Path, dict[str, Any]], None],
    plot_fn: Callable[[dict[str, Any], Path], Path],
    metrics_fn: Callable[[dict[str, Any]], dict[str, Any]],
    extra_plots: tuple[tuple[str, str, Callable[[dict[str, Any], Path], Path]], ...] = (),
) -> dict[str, Any]:
    """Execute one characterization bench on the selected engine."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if simulator == "python":
        result = simulate_python(cfg)
    elif simulator == "ngspice":
        try:
            result = simulate_ngspice(cfg, output_dir)
        except NgspiceNotFoundError:
            raise
    elif simulator == "spectre":
        try:
            result = simulate_spectre(cfg, output_dir)
        except SpectreNotFoundError:
            raise
    else:
        raise ValueError(f"Unknown simulator: {simulator}")

    write_csv_fn(output_dir / f"{report_stem}.csv", result)
    svg_path = output_dir / f"{report_stem}.svg"
    plot_fn(result, svg_path)
    figures: list[tuple[str, str]] = [(svg_path.name, report_title)]
    for extra_name, extra_caption, extra_fn in extra_plots:
        extra_path = output_dir / extra_name
        extra_fn(result, extra_path)
        figures.append((extra_path.name, extra_caption))

    metrics = metrics_fn(result)
    merge_metrics_section(output_dir, section, metrics)
    write_bench_report(
        output_dir / report_name,
        title=report_title,
        metrics=metrics,
        engine=resolve_engine_label(simulator),
        figures=tuple(figures),
    )
    return result
