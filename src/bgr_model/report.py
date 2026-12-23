"""Markdown and JSON report generators for bgr-model."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bgr_model.cli_helpers import resolve_engine_label
from bgr_model.compare import DEFAULT_REL_TOL, METRICS_FILENAME

METRICS_JSON_NAME = METRICS_FILENAME

BENCH_FIGURES: tuple[tuple[str, str], ...] = (
    ("temp_sweep.svg", "Temperature coefficient (Tsividis curvature)"),
    ("line_reg.svg", "DC line regulation"),
    ("load_reg.svg", "DC load regulation"),
    ("dropout_sweep.svg", "Smooth dropout characterization"),
    ("psrr.svg", "AC PSRR vs frequency"),
    ("noise_spectrum.svg", "Output noise spectrum"),
    ("startup_waveform.svg", "POR-gated startup transient"),
    ("trim_sweep.svg", "7-bit R3out digital trim curve"),
    ("trim_linearity.svg", "7-bit R3out trim INL / DNL"),
    ("stability_gain.svg", "Feedback loop gain magnitude"),
    ("stability_phase.svg", "Feedback loop unwrapped phase"),
    ("mismatch_hist.svg", "Monte Carlo mismatch histogram (pre vs post trim)"),
    ("mismatch_samples.svg", "Per-sample mismatch suppression"),
)

METRIC_SECTIONS: tuple[str, ...] = (
    "temp",
    "line",
    "load",
    "dropout",
    "psrr",
    "noise",
    "startup",
    "trim",
    "stability",
    "mismatch",
)


def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _figure_block(rel_path: str, caption: str) -> str:
    """Return a Markdown image block with relative path."""
    return f"![{caption}]({rel_path})\n\n*{caption}*\n"


def read_metrics_json(path: Path) -> dict[str, Any] | None:
    """Load metrics JSON if present."""
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_metrics_json(path: Path, metrics: dict[str, Any]) -> Path:
    """Write metrics dict as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return path


def format_section_metrics(section: str, metrics: dict[str, Any]) -> str:
    """Render one bench metrics section as Markdown."""
    heading = section.replace("_", " ").title()
    lines = [f"### {heading}", "", "| Metric | Value |", "| --- | --- |"]
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            lines.append(f"| `{key}` | {value:.6g} |")
        else:
            lines.append(f"| `{key}` | {value} |")
    lines.append("")
    return "\n".join(lines)


def write_bench_report(
    path: Path,
    *,
    title: str,
    metrics: dict[str, Any],
    engine: str = "python",
    figures: tuple[tuple[str, str], ...] = (),
) -> Path:
    """Write a per-bench Markdown report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        f"- **Generated:** {_utc_timestamp()}",
        f"- **Engine:** {engine}",
        "",
        "## Metrics",
        "",
        "| Key | Value |",
        "| --- | --- |",
    ]
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            lines.append(f"| `{key}` | {value:.6g} |")
        else:
            lines.append(f"| `{key}` | {value} |")
    if figures:
        lines.extend(["", "## Figures", ""])
        for rel_path, caption in figures:
            lines.append(_figure_block(rel_path, caption))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_engine_report(output_dir: Path, *, engine: str) -> Path | None:
    """Write per-engine ``REPORT.md`` linking bench reports, figures, and metrics."""
    bench_reports = sorted(
        p for p in output_dir.glob("*_REPORT.md") if p.name != "REPORT.md"
    )
    metrics_path = output_dir / METRICS_JSON_NAME
    if not bench_reports and not metrics_path.is_file():
        return None

    engine_label = resolve_engine_label(engine)
    lines = [
        f"# bgr-model — {engine_label}",
        "",
        f"- **Engine:** `{engine}`",
        f"- **Generated:** {_utc_timestamp()}",
        f"- **Output directory:** `{output_dir.name}/`",
        "",
    ]
    if bench_reports:
        lines.extend(["## Bench reports", ""])
        for report in bench_reports:
            label = report.stem.replace("_REPORT", "").replace("_", " ")
            lines.append(f"- [{label}]({report.name})")
        lines.append("")

    present_figs = [(name, cap) for name, cap in BENCH_FIGURES if (output_dir / name).is_file()]
    if present_figs:
        lines.extend(["## Figures", ""])
        for name, caption in present_figs:
            lines.append(_figure_block(name, caption))

    compare_report = output_dir.parent / "COMPARE_REPORT.md"
    if compare_report.is_file():
        lines.extend(
            [
                "## Cross-engine comparison",
                "",
                "See [COMPARE_REPORT.md](../COMPARE_REPORT.md) "
                f"(default **{DEFAULT_REL_TOL * 100:.0g}%** relative tolerance vs Python).",
                "",
            ]
        )

    report = read_metrics_json(metrics_path)
    if report is not None:
        lines.extend(["## Combined metrics", ""])
        for section in METRIC_SECTIONS:
            block = report.get(section)
            if isinstance(block, dict) and block:
                lines.append(format_section_metrics(section, block))

    lines.extend(
        [
            "## Data files",
            "",
            "| File | Description |",
            "| --- | --- |",
            f"| `{METRICS_JSON_NAME}` | All scalar metrics |",
            "| `*.csv` | Bench sweep waveforms |",
            "| `logs/` | Simulator netlists, logs, and raw outputs |",
            "",
        ]
    )
    path = output_dir / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_output_root_report(output_root: Path, *, reference_engine: str = "python") -> Path | None:
    """Write ``outputs/REPORT.md`` indexing per-engine reports and figures."""
    engines = ("python", "ngspice", "spectre")
    engine_reports = [
        (engine, output_root / engine / "REPORT.md")
        for engine in engines
        if (output_root / engine).is_dir()
    ]
    compare_path = output_root / "COMPARE_REPORT.md"
    if not engine_reports and not compare_path.is_file():
        return None

    try:
        rel_root = output_root.resolve().relative_to(Path.cwd().resolve())
        root_display = "." if str(rel_root) == "." else rel_root.as_posix()
    except ValueError:
        root_display = output_root.name

    lines = [
        "# bgr-model — simulation report",
        "",
        f"- **Generated:** {_utc_timestamp()}",
        f"- **Output root:** `{root_display}`",
        f"- **Reference engine:** `{reference_engine}`",
        "",
    ]
    if engine_reports:
        lines.extend(["## Engine reports", ""])
        for engine, report_path in engine_reports:
            if report_path.is_file():
                lines.append(f"- [{engine}]({engine}/REPORT.md)")
            else:
                lines.append(f"- `{engine}/` (no REPORT.md yet)")
        lines.append("")

    if compare_path.is_file():
        lines.extend(
            ["## Cross-engine comparison", "", "[COMPARE_REPORT.md](COMPARE_REPORT.md)", ""]
        )

    ref_dir = output_root / reference_engine
    present_figs = [(name, cap) for name, cap in BENCH_FIGURES if (ref_dir / name).is_file()]
    if present_figs:
        lines.extend([f"## Figures ({reference_engine})", ""])
        for name, caption in present_figs:
            lines.append(_figure_block(f"{reference_engine}/{name}", caption))

    path = output_root / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
