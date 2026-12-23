"""Tests for report generation, comparison tables, and /dev-plot styling."""

from __future__ import annotations

from pathlib import Path

from bgr_model.compare import compare_engine_metrics, format_compare_table
from bgr_model.plot_style import COLOR_SEQUENCE
from bgr_model.report import write_engine_report, write_output_root_report


def test_dev_plot_color_sequence() -> None:
    """Palette follows /dev-plot order: blue, red, purple, orange, green."""
    assert COLOR_SEQUENCE == ("#0033cc", "#cc0000", "#7f3fbf", "#e67300", "#008000")


def test_write_engine_and_root_reports(tmp_path: Path) -> None:
    """Engine and root REPORT.md files link figures, bench reports, and metrics."""
    py_dir = tmp_path / "python"
    py_dir.mkdir()
    (py_dir / "temp_sweep.svg").write_text("<svg></svg>", encoding="utf-8")
    (py_dir / "TEMP_REPORT.md").write_text("# Temp", encoding="utf-8")
    (py_dir / "bgr_metrics.json").write_text(
        '{"temp": {"vref_at_t0_v": 1.25, "tc_box_ppm_per_k": 14.3, "source": "python"}}',
        encoding="utf-8",
    )
    ng_dir = tmp_path / "ngspice"
    ng_dir.mkdir()
    (ng_dir / "bgr_metrics.json").write_text(
        '{"temp": {"vref_at_t0_v": 1.2501, "tc_box_ppm_per_k": 14.31, "source": "ngspice"}}',
        encoding="utf-8",
    )

    cmp_res = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice"),
        metric_keys=("temp.vref_at_t0_v", "temp.tc_box_ppm_per_k"),
        rtol=0.02,
    )
    assert cmp_res.passed
    md = format_compare_table(cmp_res)
    (tmp_path / "COMPARE_REPORT.md").write_text(md, encoding="utf-8")

    eng_rep = write_engine_report(py_dir, engine="python")
    root_rep = write_output_root_report(tmp_path)
    assert eng_rep is not None and "temp_sweep.svg" in eng_rep.read_text(encoding="utf-8")
    assert root_rep is not None and "COMPARE_REPORT.md" in root_rep.read_text(encoding="utf-8")


def test_compare_strict_mode_rejects_empty_or_missing_engines_and_metrics(tmp_path: Path) -> None:
    """Strict parity comparison never returns PASS on empty rows or missing engines/metrics."""
    # 1. Empty directory -> FAIL in both strict and non-strict modes
    empty_strict = compare_engine_metrics(tmp_path, strict=True)
    assert not empty_strict.passed
    assert empty_strict.rows == []
    assert empty_strict.missing_engines == ("python", "ngspice", "spectre")
    assert not compare_engine_metrics(tmp_path, strict=False).passed

    # 2. Only python present -> FAIL
    py_dir = tmp_path / "python"
    py_dir.mkdir()
    (py_dir / "bgr_metrics.json").write_text(
        '{"temp": {"vref_at_t0_v": 1.25}}',
        encoding="utf-8",
    )
    assert not compare_engine_metrics(tmp_path, strict=True).passed
    assert not compare_engine_metrics(tmp_path, strict=False).passed

    # 3. Missing requested engine (spectre) -> FAIL in strict mode, PASS in non-strict mode
    ng_dir = tmp_path / "ngspice"
    ng_dir.mkdir()
    (ng_dir / "bgr_metrics.json").write_text(
        '{"temp": {"vref_at_t0_v": 1.2501}}',
        encoding="utf-8",
    )
    miss_eng = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice", "spectre"),
        metric_keys=("temp.vref_at_t0_v",),
        strict=True,
    )
    assert not miss_eng.passed
    assert miss_eng.missing_engines == ("spectre",)
    table_md = format_compare_table(miss_eng)
    assert "Missing engines" in table_md
    assert "Overall: **FAIL**" in table_md

    allow_miss = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice", "spectre"),
        metric_keys=("temp.vref_at_t0_v",),
        strict=False,
    )
    assert allow_miss.passed
    assert len(allow_miss.rows) == 1

    # 4. All 3 engines present, but one metric missing/null -> FAIL in strict mode
    sp_dir = tmp_path / "spectre"
    sp_dir.mkdir()
    (sp_dir / "bgr_metrics.json").write_text(
        '{"temp": {"vref_at_t0_v": 1.25}, "startup": {"t_settle_s": null}}',
        encoding="utf-8",
    )
    (py_dir / "bgr_metrics.json").write_text(
        '{"temp": {"vref_at_t0_v": 1.25}, "startup": {"t_settle_s": 3.45e-4}}',
        encoding="utf-8",
    )
    (ng_dir / "bgr_metrics.json").write_text(
        '{"temp": {"vref_at_t0_v": 1.25}, "startup": {"t_settle_s": 3.45e-4}}',
        encoding="utf-8",
    )
    miss_metric = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice", "spectre"),
        metric_keys=("temp.vref_at_t0_v", "startup.t_settle_s"),
        strict=True,
    )
    assert not miss_metric.passed
    assert ("spectre", "startup.t_settle_s") in miss_metric.missing_metrics
    assert "Missing metrics" in format_compare_table(miss_metric)

    # 5. Zero requested metric keys -> FAIL even in non-strict mode
    assert not compare_engine_metrics(tmp_path, metric_keys=(), strict=True).passed
    assert not compare_engine_metrics(tmp_path, metric_keys=(), strict=False).passed
