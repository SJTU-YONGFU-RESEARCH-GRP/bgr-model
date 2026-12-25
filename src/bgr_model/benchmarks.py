"""Silicon literature benchmark suite (Banba 1999, Brokaw 1974, Malcovati 2001).

Loads physical ``BgrConfig`` definitions from ``docs/paper_benchmarks.yaml`` with
forward-compatible filtering for optional P1 curvature/BJT/TC2 fields, executes
Python + native ngspice + native Spectre sweeps, validates published acceptance
gates and 3-engine parity, and emits JSON, Markdown, and standalone ``/dev-plot``
SVG plots.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from bgr_model.compare import within_relative_tol
from bgr_model.config import BenchSweepConfig, BgrConfig, BgrNoiseConfig, BgrTopology
from bgr_model.dropout import simulate_dropout
from bgr_model.io import package_root
from bgr_model.line_reg import simulate_line_reg
from bgr_model.ngspice_engine import (
    simulate_dropout_ngspice,
    simulate_line_reg_ngspice,
    simulate_noise_ngspice,
    simulate_psrr_ngspice,
    simulate_temp_sweep_ngspice,
)
from bgr_model.noise import simulate_noise
from bgr_model.plot_style import (
    COLOR_SEQUENCE,
    FIGSIZE,
    LABEL_SIZE,
    LINEWIDTH_MAIN,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)
from bgr_model.psrr import simulate_psrr
from bgr_model.spectre_engine import (
    simulate_dropout_spectre,
    simulate_line_reg_spectre,
    simulate_noise_spectre,
    simulate_psrr_spectre,
    simulate_temp_sweep_spectre,
)
from bgr_model.temp import simulate_temp_sweep


def default_benchmarks_yaml_path() -> Path:
    """Resolve ``paper_benchmarks.yaml`` from repo checkout or packaged ``_data``."""
    repo_yaml = package_root() / "docs" / "paper_benchmarks.yaml"
    if repo_yaml.is_file():
        return repo_yaml
    pkg_yaml = Path(__file__).resolve().parent / "_data" / "paper_benchmarks.yaml"
    if pkg_yaml.is_file():
        return pkg_yaml
    return repo_yaml


DEFAULT_BENCHMARKS_YAML = default_benchmarks_yaml_path()
DEFAULT_BENCHMARK_ENGINES: tuple[str, ...] = ("python", "ngspice", "spectre")
BENCHMARK_PARITY_METRICS: tuple[str, ...] = (
    "temp.vref_at_t0_v",
    "temp.tc_box_ppm_per_k",
    "line.line_reg_v_per_v",
    "line.vref_at_vdd_nom_v",
    "dropout.vdd_dropout_v",
    "dropout.dropout_v",
    "psrr.psrr_dc_db",
    "psrr.psrr_1khz_db",
    "psrr.psrr_1mhz_db",
    "noise.en_white_v_per_sqrt_hz",
    "noise.integrated_noise_v",
)

# Optional P1 fields recognized for explicit tracking.
KNOWN_P1_OPTIONAL_FIELDS: frozenset[str] = frozenset(
    {
        "curv_comp_gain",
        "r1_tc2_ppm_per_k2",
        "r2_tc2_ppm_per_k2",
        "r3_tc2_ppm_per_k2",
        "beta_0",
        "beta_xtb",
        "r_base_err_ohm",
        "ibias_ptat_frac",
    }
)


@dataclass(frozen=True)
class PaperBenchmarkSpec:
    """Loaded specification for one published silicon bandgap reference."""

    paper_id: str
    short_name: str
    citation: dict[str, Any]
    published_specs: dict[str, Any]
    raw_bgr_config: dict[str, Any]
    acceptance_gates: dict[str, Any]
    config: BgrConfig
    applied_p1_fields: tuple[str, ...]
    filtered_p1_fields: tuple[str, ...]
    curvature_comp_available: bool


@dataclass(frozen=True)
class GateCheck:
    """Result of one published-spec acceptance gate or configuration check."""

    name: str
    actual: float
    limit: str
    passed: bool
    note: str = ""
    kind: str = "measurement"


@dataclass(frozen=True)
class BenchmarkParityRow:
    """Cross-engine parity row for one scalar metric on one paper benchmark."""

    metric: str
    reference: float
    values: dict[str, float]
    max_rel_err: float
    passed: bool


@dataclass(frozen=True)
class PaperBenchmarkResult:
    """Complete simulation, gate, and cross-engine parity result for one paper."""

    spec: PaperBenchmarkSpec
    engines_run: tuple[str, ...]
    metrics_by_engine: dict[str, dict[str, dict[str, float]]]
    curves_by_engine: dict[str, dict[str, dict[str, np.ndarray]]]
    gates: list[GateCheck]
    parity_rows: list[BenchmarkParityRow]
    all_gates_passed: bool
    parity_passed: bool
    passed: bool
    parity_status: str = "PASS"


def _coerce_yaml_scalar(val: Any, default_val: Any) -> Any:
    """Coerce YAML 1.1 scientific-notation strings (e.g. '10.0e6') to numeric types."""
    if isinstance(val, str):
        if isinstance(default_val, bool):
            return val.strip().lower() in ("true", "1", "yes", "on")
        if isinstance(default_val, int):
            return int(float(val))
        if isinstance(default_val, float) or default_val is None:
            try:
                return float(val)
            except ValueError:
                return val
    return val


def _filter_dataclass_kwargs(
    raw: dict[str, Any],
    cls: type[Any],
    *,
    allowed_optional: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], list[str]]:
    """Keep known fields in ``cls.__dataclass_fields__`` and reject unknown typos."""
    fields = cls.__dataclass_fields__
    kept: dict[str, Any] = {}
    filtered: list[str] = []
    unknown: list[str] = []
    for key, val in raw.items():
        if key in fields:
            kept[key] = _coerce_yaml_scalar(val, fields[key].default)
        elif key in allowed_optional:
            filtered.append(str(key))
        else:
            unknown.append(str(key))
    if unknown:
        raise ValueError(
            f"Unknown {cls.__name__} configuration key(s): {', '.join(sorted(unknown))}"
        )
    return kept, filtered


def build_bgr_config_from_dict(
    raw: dict[str, Any],
) -> tuple[BgrConfig, tuple[str, ...], tuple[str, ...], bool]:
    """Build a ``BgrConfig`` from YAML data, strictly rejecting unknown config keys.

    Returns ``(config, applied_p1_fields, filtered_p1_fields, curvature_comp_available)``.
    Recognized P1 keys (``KNOWN_P1_OPTIONAL_FIELDS``) are applied when present in
    ``BgrConfig.__dataclass_fields__``; any unrecognized/misspelled key raises
    ``ValueError`` instead of silently degrading acceptance gates.
    """
    payload = dict(raw)

    sweep_raw = payload.pop("sweep", None)
    noise_raw = payload.pop("noise", None)

    if "topology" in payload and not isinstance(payload["topology"], BgrTopology):
        payload["topology"] = BgrTopology(str(payload["topology"]).strip().lower())

    kept, filtered = _filter_dataclass_kwargs(
        payload, BgrConfig, allowed_optional=KNOWN_P1_OPTIONAL_FIELDS
    )
    applied_p1 = tuple(sorted(k for k in kept if k in KNOWN_P1_OPTIONAL_FIELDS))
    filtered_p1 = tuple(sorted(filtered))

    if isinstance(sweep_raw, dict):
        sweep_kept, _ = _filter_dataclass_kwargs(sweep_raw, BenchSweepConfig)
        kept["sweep"] = BenchSweepConfig(**sweep_kept)
    if isinstance(noise_raw, dict):
        noise_kept, _ = _filter_dataclass_kwargs(noise_raw, BgrNoiseConfig)
        kept["noise"] = BgrNoiseConfig(**noise_kept)

    cfg = BgrConfig(**kept)
    curv_available = (
        "curv_comp_gain" in BgrConfig.__dataclass_fields__
        and "curv_comp_gain" in raw
        and float(raw.get("curv_comp_gain", 0.0)) != 0.0
    )
    return cfg, applied_p1, filtered_p1, curv_available


def load_paper_benchmarks_raw(yaml_path: Path | None = None) -> dict[str, Any]:
    """Load raw YAML dictionary from ``docs/paper_benchmarks.yaml``."""
    path = DEFAULT_BENCHMARKS_YAML if yaml_path is None else Path(yaml_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "benchmarks" not in data:
        raise ValueError(f"Invalid paper benchmark YAML schema: {path}")
    return data


def load_paper_benchmarks(
    yaml_path: Path | None = None,
    *,
    paper_ids: tuple[str, ...] | None = None,
) -> list[PaperBenchmarkSpec]:
    """Load and validate all (or selected) silicon paper benchmarks."""
    data = load_paper_benchmarks_raw(yaml_path)
    raw_entries = data["benchmarks"]
    if not isinstance(raw_entries, dict):
        raise ValueError("'benchmarks' in paper_benchmarks.yaml must be a mapping")

    specs: list[PaperBenchmarkSpec] = []
    for key, entry in raw_entries.items():
        if paper_ids is not None and key not in paper_ids:
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Benchmark entry '{key}' must be a mapping")
        raw_cfg = entry.get("bgr_config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Benchmark '{key}' missing 'bgr_config' mapping")
        cfg, applied_p1, filtered_p1, curv_avail = build_bgr_config_from_dict(raw_cfg)
        specs.append(
            PaperBenchmarkSpec(
                paper_id=str(entry.get("id", key)),
                short_name=str(entry.get("short_name", key)),
                citation=dict(entry.get("citation", {})),
                published_specs=dict(entry.get("published_specs", {})),
                raw_bgr_config=dict(raw_cfg),
                acceptance_gates=dict(entry.get("acceptance_gates", {})),
                config=cfg,
                applied_p1_fields=applied_p1,
                filtered_p1_fields=filtered_p1,
                curvature_comp_available=curv_avail,
            )
        )
    if not specs:
        raise ValueError("No paper benchmarks matched selection")
    return specs


_T = TypeVar("_T")


def _run_with_spectre_retry(
    fn: Callable[[], _T],
    *,
    max_attempts: int = 3,
    backoff_s: float = 1.5,
) -> _T:
    """Retry transient Slurm/Spectre invocation blips."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except (RuntimeError, FileNotFoundError) as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            time.sleep(backoff_s * attempt)
    assert last_exc is not None
    raise last_exc


def _run_engine_benches(
    cfg: BgrConfig,
    *,
    engine: str,
    work_dir: Path,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, np.ndarray]]]:
    """Run temp, line, dropout, PSRR, and noise benches on one simulation engine."""
    if engine == "python":
        t_res = simulate_temp_sweep(cfg)
        l_res = simulate_line_reg(cfg)
        d_res = simulate_dropout(cfg)
        p_res = simulate_psrr(cfg)
        n_res = simulate_noise(cfg)
    elif engine == "ngspice":
        t_res = simulate_temp_sweep_ngspice(cfg, work_dir)
        l_res = simulate_line_reg_ngspice(cfg, work_dir)
        d_res = simulate_dropout_ngspice(cfg, work_dir)
        p_res = simulate_psrr_ngspice(cfg, work_dir)
        n_res = simulate_noise_ngspice(cfg, work_dir)
    elif engine == "spectre":
        t_res = _run_with_spectre_retry(lambda: simulate_temp_sweep_spectre(cfg, work_dir))
        l_res = _run_with_spectre_retry(lambda: simulate_line_reg_spectre(cfg, work_dir))
        d_res = _run_with_spectre_retry(lambda: simulate_dropout_spectre(cfg, work_dir))
        p_res = _run_with_spectre_retry(lambda: simulate_psrr_spectre(cfg, work_dir))
        n_res = _run_with_spectre_retry(lambda: simulate_noise_spectre(cfg, work_dir))
    else:
        raise ValueError(f"Unsupported benchmark engine: {engine}")

    metrics: dict[str, dict[str, float]] = {
        "temp": {
            "vref_at_t0_v": float(t_res["vref_at_t0_v"]),
            "tc_box_ppm_per_k": float(t_res["tc_box_ppm_per_k"]),
            "curvature_span_v": float(t_res["curvature_span_v"]),
            "vref_min_v": float(t_res["vref_min_v"]),
            "vref_max_v": float(t_res["vref_max_v"]),
        },
        "line": {
            "line_reg_v_per_v": float(l_res["line_reg_v_per_v"]),
            "line_reg_ppm_per_v": float(l_res["line_reg_ppm_per_v"]),
            "vref_at_vdd_nom_v": float(l_res["vref_at_vdd_nom_v"]),
        },
        "dropout": {
            "vref_nominal_v": float(d_res["vref_nominal_v"]),
            "vdd_dropout_v": float(d_res["vdd_dropout_v"]),
            "dropout_v": float(d_res["dropout_v"]),
        },
        "psrr": {
            "psrr_dc_db": float(p_res["psrr_dc_db"]),
            "psrr_1khz_db": float(p_res["psrr_1khz_db"]),
            "psrr_1mhz_db": float(p_res["psrr_1mhz_db"]),
            "psrr_min_db": float(p_res["psrr_min_db"]),
        },
        "noise": {
            "en_1hz_v_per_sqrt_hz": float(n_res["en_1hz_v_per_sqrt_hz"]),
            "en_white_v_per_sqrt_hz": float(n_res["en_white_v_per_sqrt_hz"]),
            "flicker_corner_hz": float(n_res["flicker_corner_hz"]),
            "integrated_noise_v": float(n_res["integrated_noise_v"]),
        },
    }
    curves: dict[str, dict[str, np.ndarray]] = {
        "temp": {"x": t_res["temp_c"], "y": t_res["vref_v"]},
        "line": {"x": l_res["vdd_v"], "y": l_res["vref_v"]},
        "dropout": {"x": d_res["vdd_v"], "y": d_res["vref_v"]},
        "psrr": {"x": p_res["frequency_hz"], "y": p_res["psrr_db"]},
        "noise": {"x": n_res["frequency_hz"], "y": n_res["en_v_per_sqrt_hz"]},
    }
    return metrics, curves


def _evaluate_gates(
    spec: PaperBenchmarkSpec,
    py_metrics: dict[str, dict[str, float]],
) -> list[GateCheck]:
    """Check Python benchmark metrics against the published silicon acceptance gates."""
    gates_cfg = spec.acceptance_gates
    checks: list[GateCheck] = []

    if "vref_nom_v" in gates_cfg and "vref_tol_v" in gates_cfg:
        target = float(gates_cfg["vref_nom_v"])
        tol = float(gates_cfg["vref_tol_v"])
        actual = py_metrics["temp"]["vref_at_t0_v"]
        checks.append(
            GateCheck(
                name="vref_at_t0_v",
                actual=actual,
                limit=f"{target:.4f} +/- {tol:.4f} V",
                passed=abs(actual - target) <= tol,
            )
        )

    tc_actual = py_metrics["temp"]["tc_box_ppm_per_k"]
    tc_min = float(gates_cfg.get("tc_min_ppm_per_k", 0.0))
    if "tc_max_ppm_per_k_curv_comp" in gates_cfg:
        if "curv_comp_gain" in BgrConfig.__dataclass_fields__:
            tc_max = float(gates_cfg["tc_max_ppm_per_k_curv_comp"])
            tc_note = (
                "P1 curvature compensation active"
                if spec.curvature_comp_available
                else "curv-comp gate enforced (curv_comp_gain=0)"
            )
        else:
            tc_max = float(gates_cfg.get("tc_max_ppm_per_k", 100.0))
            tc_note = "1st-order Tsividis baseline (curvature_comp_available=False)"
    else:
        tc_max = float(gates_cfg.get("tc_max_ppm_per_k", 100.0))
        tc_note = "1st-order Tsividis curvature"
    checks.append(
        GateCheck(
            name="tc_box_ppm_per_k",
            actual=tc_actual,
            limit=f"[{tc_min:.1f}, {tc_max:.1f}] ppm/K",
            passed=(tc_min <= tc_actual <= tc_max),
            note=tc_note,
        )
    )

    if "vdd_dropout_max_v" in gates_cfg:
        vdd_max = float(gates_cfg["vdd_dropout_max_v"])
        actual = py_metrics["dropout"]["vdd_dropout_v"]
        checks.append(
            GateCheck(
                name="vdd_dropout_v",
                actual=actual,
                limit=f"<= {vdd_max:.3f} V",
                passed=actual <= vdd_max,
            )
        )

    if "psrr_dc_min_db" in gates_cfg:
        psrr_min = float(gates_cfg["psrr_dc_min_db"])
        actual = py_metrics["psrr"]["psrr_dc_db"]
        checks.append(
            GateCheck(
                name="psrr_dc_db",
                actual=actual,
                limit=f">= {psrr_min:.1f} dB",
                passed=actual >= psrr_min,
            )
        )

    if "iq_max_a" in gates_cfg:
        iq_max = float(gates_cfg["iq_max_a"])
        actual = float(spec.config.iq_a)
        checks.append(
            GateCheck(
                name="iq_a",
                actual=actual,
                limit=f"<= {iq_max:.3e} A",
                passed=actual <= iq_max,
                note="Configured quiescent current check",
                kind="config_check",
            )
        )

    if "ptat_gain_mult_exact" in gates_cfg:
        expected = float(gates_cfg["ptat_gain_mult_exact"])
        actual = float(spec.config.ptat_gain_mult)
        checks.append(
            GateCheck(
                name="ptat_gain_mult",
                actual=actual,
                limit=f"== {expected:.1f}",
                passed=math.isclose(actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-12),
                note="Configured topology PTAT multiplier check",
                kind="config_check",
            )
        )

    return checks


def _lookup_metric(metrics: dict[str, dict[str, float]], key: str) -> float:
    section, field = key.split(".", 1)
    return float(metrics[section][field])


def _evaluate_parity(
    metrics_by_engine: dict[str, dict[str, dict[str, float]]],
    *,
    engines: tuple[str, ...],
    rtol: float,
) -> tuple[list[BenchmarkParityRow], str]:
    """Compare ngspice and Spectre scalar metrics against the Python reference."""
    if "python" not in metrics_by_engine or len(engines) < 2:
        return [], "NOT_RUN"

    rows: list[BenchmarkParityRow] = []
    all_passed = True
    ref_metrics = metrics_by_engine["python"]
    for key in BENCHMARK_PARITY_METRICS:
        ref_val = _lookup_metric(ref_metrics, key)
        values = {eng: _lookup_metric(metrics_by_engine[eng], key) for eng in engines}
        ref_mag = max(abs(ref_val), 1.0e-30)
        max_rel_err = max(abs(v - ref_val) / ref_mag for v in values.values())
        row_ok = all(within_relative_tol(ref_val, v, rtol=rtol) for v in values.values())
        all_passed = all_passed and row_ok
        rows.append(
            BenchmarkParityRow(
                metric=key,
                reference=ref_val,
                values=values,
                max_rel_err=max_rel_err,
                passed=row_ok,
            )
        )
    return rows, ("PASS" if all_passed else "FAIL")


def run_benchmark_for_paper(
    spec: PaperBenchmarkSpec,
    output_dir: Path,
    *,
    engines: tuple[str, ...] = DEFAULT_BENCHMARK_ENGINES,
) -> PaperBenchmarkResult:
    """Execute one paper benchmark across the requested simulation engines."""
    if not engines:
        raise ValueError("engines must be non-empty")
    paper_work = output_dir / "logs" / spec.paper_id
    metrics_by_engine: dict[str, dict[str, dict[str, float]]] = {}
    curves_by_engine: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for engine in engines:
        eng_metrics, eng_curves = _run_engine_benches(
            spec.config,
            engine=engine,
            work_dir=paper_work,
        )
        metrics_by_engine[engine] = eng_metrics
        curves_by_engine[engine] = eng_curves

    ref_engine = "python" if "python" in metrics_by_engine else engines[0]
    gates = _evaluate_gates(spec, metrics_by_engine[ref_engine])
    all_gates_passed = all(g.passed for g in gates)
    rtol = float(spec.acceptance_gates.get("engine_parity_rel_tol", 0.001))
    parity_rows, parity_status = _evaluate_parity(
        metrics_by_engine,
        engines=engines,
        rtol=rtol,
    )
    parity_passed = parity_status == "PASS"
    overall_ok = all_gates_passed and (parity_status != "FAIL")
    return PaperBenchmarkResult(
        spec=spec,
        engines_run=tuple(engines),
        metrics_by_engine=metrics_by_engine,
        curves_by_engine=curves_by_engine,
        gates=gates,
        parity_rows=parity_rows,
        all_gates_passed=all_gates_passed,
        parity_passed=parity_passed,
        passed=overall_ok,
        parity_status=parity_status,
    )


def plot_benchmark_curves(
    results: list[PaperBenchmarkResult],
    output_dir: Path,
) -> list[Path]:
    """Generate standalone ``/dev-plot`` SVGs (1 figure/file, blue/red/purple palette)."""
    apply_rcparams()
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    engine_styles = {
        "python": (COLOR_SEQUENCE[0], "-", LINEWIDTH_MAIN, 1.0),
        "ngspice": (COLOR_SEQUENCE[1], "--", 3.0, 0.92),
        "spectre": (COLOR_SEQUENCE[2], ":", 2.8, 0.95),
    }

    bench_specs = (
        ("temp", "temp_sweep", "Temperature (°C)", "Vref (V)", "Temperature Sweep", "linear"),
        ("line", "line_reg", "VDD (V)", "Vref (V)", "Line Regulation", "linear"),
        ("dropout", "dropout", "VDD (V)", "Vref (V)", "Smooth Dropout Sweep", "linear"),
        ("psrr", "psrr", "Frequency (Hz)", "PSRR (dB)", "PSRR vs Frequency", "semilogx"),
        (
            "noise",
            "noise",
            "Frequency (Hz)",
            "Noise Density (nV/√Hz)",
            "Output Noise Spectrum",
            "loglog",
        ),
    )

    # 1. Per-paper 3-engine standalone plots (1 axes per SVG)
    for res in results:
        pid = res.spec.paper_id
        for key, stem, xlabel, ylabel, label_title, scale in bench_specs:
            fig, ax = plt.subplots(figsize=FIGSIZE)
            plotted = 0
            for eng in res.engines_run:
                curve = res.curves_by_engine[eng][key]
                x = curve["x"]
                y = curve["y"] * 1.0e9 if key == "noise" else curve["y"]
                color, ls, lw, alpha = engine_styles.get(
                    eng, (COLOR_SEQUENCE[0], "-", 3.0, 1.0)
                )
                if scale == "semilogx":
                    ax.semilogx(x, y, color=color, ls=ls, lw=lw, alpha=alpha, label=eng)
                elif scale == "loglog":
                    mask = (x > 0.0) & (y > 0.0)
                    if np.any(mask):
                        ax.loglog(
                            x[mask], y[mask], color=color, ls=ls, lw=lw, alpha=alpha, label=eng
                        )
                else:
                    ax.plot(x, y, color=color, ls=ls, lw=lw, alpha=alpha, label=eng)
                plotted += 1
            if not plotted:
                plt.close(fig)
                continue
            ax.set_title(f"{res.spec.short_name} — {label_title}", fontsize=TITLE_SIZE)
            ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
            ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
            apply_style(ax, grid_axis="both" if scale in ("semilogx", "loglog") else None)
            ax.legend(loc="best")
            out_svg = plots_dir / f"{pid}_{stem}.svg"
            fig.tight_layout()
            fig.savefig(out_svg, format="svg", bbox_inches="tight")
            plt.close(fig)
            written.append(out_svg)

    # 2. Cross-paper normalized temperature curvature overlay (3 papers -> Blue/Red/Purple)
    if results:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for idx, res in enumerate(results):
            ref_eng = "python" if "python" in res.curves_by_engine else res.engines_run[0]
            curve = res.curves_by_engine[ref_eng]["temp"]
            v0 = res.metrics_by_engine[ref_eng]["temp"]["vref_at_t0_v"]
            drift_ppm = ((curve["y"] - v0) / max(abs(v0), 1.0e-30)) * 1.0e6
            color = COLOR_SEQUENCE[idx % len(COLOR_SEQUENCE)]
            tc = res.metrics_by_engine[ref_eng]["temp"]["tc_box_ppm_per_k"]
            ax.plot(
                curve["x"],
                drift_ppm,
                color=color,
                lw=LINEWIDTH_MAIN,
                label=f"{res.spec.paper_id} ({tc:.1f} ppm/K)",
            )
        ax.set_title("JSSC Silicon Benchmarks — Normalized Thermal Drift", fontsize=TITLE_SIZE)
        ax.set_xlabel("Temperature (°C)", fontsize=LABEL_SIZE)
        ax.set_ylabel("ΔVref / Vref(T0) (ppm)", fontsize=LABEL_SIZE)
        apply_style(ax)
        ax.legend(loc="best")
        out_svg = plots_dir / "papers_temp_drift_ppm.svg"
        fig.tight_layout()
        fig.savefig(out_svg, format="svg", bbox_inches="tight")
        plt.close(fig)
        written.append(out_svg)

    return written


def _serialize_results(results: list[PaperBenchmarkResult]) -> dict[str, Any]:
    """Convert benchmark results into a JSON-serializable summary payload."""
    papers_payload: dict[str, Any] = {}
    for res in results:
        spec = res.spec
        papers_payload[spec.paper_id] = {
            "paper_id": spec.paper_id,
            "short_name": spec.short_name,
            "citation": spec.citation,
            "published_specs": spec.published_specs,
            "topology": spec.config.topology.value,
            "ptat_gain_mult": float(spec.config.ptat_gain_mult),
            "effective_r2_over_r1": float(spec.config.effective_r2_over_r1),
            "curvature_comp_available": spec.curvature_comp_available,
            "applied_p1_fields": list(spec.applied_p1_fields),
            "filtered_p1_fields": list(spec.filtered_p1_fields),
            "engines_run": list(res.engines_run),
            "metrics_by_engine": res.metrics_by_engine,
            "gates": [
                {
                    "name": g.name,
                    "kind": g.kind,
                    "actual": g.actual,
                    "limit": g.limit,
                    "passed": g.passed,
                    "note": g.note,
                }
                for g in res.gates
            ],
            "parity": [
                {
                    "metric": row.metric,
                    "reference": row.reference,
                    "values": row.values,
                    "max_rel_err": row.max_rel_err,
                    "passed": row.passed,
                }
                for row in res.parity_rows
            ],
            "all_gates_passed": res.all_gates_passed,
            "parity_status": res.parity_status,
            "parity_passed": res.parity_passed,
            "passed": res.passed,
        }
    return {
        "schema": "bgr_model.paper_benchmark_summary.v1",
        "overall_passed": bool(results) and all(r.passed for r in results),
        "papers": papers_payload,
    }


def format_benchmark_report(
    results: list[PaperBenchmarkResult],
    *,
    plot_paths: list[Path] | None = None,
) -> str:
    """Format a Markdown silicon literature benchmark report."""
    overall = bool(results) and all(r.passed for r in results)
    n_eng = len(results[0].engines_run) if results else 0
    parity_col = f"{n_eng}-Engine Parity" if n_eng >= 2 else "Engine Parity"
    lines: list[str] = [
        "# Silicon Literature Benchmark Report (JSSC 1974 / 1999 / 2001)",
        "",
        f"- **Overall Verdict:** **{'PASS' if overall else 'FAIL'}**",
        f"- **Benchmarks Evaluated:** {len(results)}",
        f"- **Engines:** {', '.join(results[0].engines_run) if results else '(none)'}",
        "",
        "## Summary Comparison (Published Silicon vs `bgr-model`)",
        "",
        (
            "| Paper | Topology | Published Vref | Sim Vref (T0) | Sim Temp Range | "
            f"Published TC | Sim TC (Box) | Sim VDD_dropout | Curv Comp Active | "
            f"Gates | {parity_col} |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for res in results:
        spec = res.spec
        ref_eng = "python" if "python" in res.metrics_by_engine else res.engines_run[0]
        m = res.metrics_by_engine[ref_eng]
        pub = spec.published_specs
        t_range = [spec.config.sweep.temp_start_c, spec.config.sweep.temp_stop_c]
        if "tc_published_curv_comp_ppm_per_k" in pub:
            pub_tc = f"{pub['tc_published_curv_comp_ppm_per_k']} ppm/°C (curv-comp)"
        elif "derived_box_tc_ppm_per_k" in pub:
            pub_tc = f"~{pub['derived_box_tc_ppm_per_k']} ppm/K (derived)"
        elif "tc_published_note" in pub:
            pub_tc = "N/A (see note)"
        else:
            tc_val = pub.get(
                "tc_published_untrimmed_ppm_per_k",
                pub.get("tc_published_ppm_per_k", "n/a"),
            )
            pub_tc = f"{tc_val} ppm/°C"
        lines.append(
            f"| `{spec.paper_id}` | `{spec.config.topology.value}` | "
            f"{float(pub.get('vref_nom_v', 0.0)):.3f} V | "
            f"{m['temp']['vref_at_t0_v']:.6f} V | "
            f"{t_range[0]:.0f}..{t_range[1]:.0f} °C | "
            f"{pub_tc} | "
            f"{m['temp']['tc_box_ppm_per_k']:.2f} ppm/K | "
            f"{m['dropout']['vdd_dropout_v']:.4f} V | "
            f"`{spec.curvature_comp_available}` | "
            f"{'PASS' if res.all_gates_passed else 'FAIL'} | "
            f"{res.parity_status} |"
        )

    for res in results:
        spec = res.spec
        cit = spec.citation
        ref_eng = "python" if "python" in res.metrics_by_engine else res.engines_run[0]
        lines.extend(
            [
                "",
                f"## {spec.short_name}",
                "",
                f"- **Citation:** {cit.get('authors', '')}, *\"{cit.get('title', '')}\"*, "
                f"{cit.get('journal', '')}, Vol. {cit.get('volume', '')}, "
                f"No. {cit.get('number', '')}, "
                f"pp. {cit.get('pages', '')}, {cit.get('month', '')} {cit.get('year', '')} "
                f"(DOI: `{cit.get('doi', '')}`).",
                f"- **Process:** {cit.get('process', 'n/a')}",
                f"- **Topology / PTAT mult / R2/R1:** `{spec.config.topology.value}` / "
                f"`{spec.config.ptat_gain_mult:.1f}` / `{spec.config.effective_r2_over_r1:.4f}`",
                f"- **Curvature Compensation Available (`P1`):** `{spec.curvature_comp_available}`",
            ]
        )
        if spec.applied_p1_fields:
            lines.append(f"- **Applied P1 Fields:** `{', '.join(spec.applied_p1_fields)}`")
        if spec.filtered_p1_fields:
            filtered_str = ", ".join(spec.filtered_p1_fields)
            lines.append(
                f"- **Filtered Optional P1 Fields (pending P1 merge):** `{filtered_str}`"
            )

        lines.extend(
            [
                "",
                "### Acceptance Gates & Configuration Checks",
                "",
                "| Gate | Kind | Actual | Limit | Pass | Note |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for g in res.gates:
            lines.append(
                f"| `{g.name}` | `{g.kind}` | `{g.actual:.6g}` | {g.limit} | "
                f"{'PASS' if g.passed else 'FAIL'} | {g.note} |"
            )

        if res.parity_rows:
            eng_cols = " | ".join(res.engines_run)
            eng_sep = " | ".join(["---"] * len(res.engines_run))
            lines.extend(
                [
                    "",
                    "### Cross-Engine Parity",
                    "",
                    f"| Metric | {eng_cols} | Max Rel Err | Pass |",
                    f"| --- | {eng_sep} | --- | --- |",
                ]
            )
            for row in res.parity_rows:
                vals = " | ".join(f"{row.values[e]:.6g}" for e in res.engines_run)
                lines.append(
                    f"| `{row.metric}` | {vals} | {row.max_rel_err * 100.0:.4f}% | "
                    f"{'PASS' if row.passed else 'FAIL'} |"
                )

    if plot_paths:
        lines.extend(["", "## Generated `/dev-plot` SVG Artifacts", ""])
        for p in plot_paths:
            lines.append(f"- `{p.name}`")

    lines.append("")
    return "\n".join(lines)


def write_benchmark_report(
    results: list[PaperBenchmarkResult],
    output_dir: Path,
    *,
    plot_paths: list[Path] | None = None,
) -> tuple[Path, Path]:
    """Write ``benchmark_summary.json`` and ``BENCHMARK_REPORT.md`` under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "benchmark_summary.json"
    report_path = output_dir / "BENCHMARK_REPORT.md"

    payload = _serialize_results(results)
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(
        format_benchmark_report(results, plot_paths=plot_paths),
        encoding="utf-8",
    )
    return summary_path, report_path


def run_all_paper_benchmarks(
    output_dir: Path,
    *,
    yaml_path: Path | None = None,
    engines: tuple[str, ...] = DEFAULT_BENCHMARK_ENGINES,
    paper_ids: tuple[str, ...] | None = None,
    generate_plots: bool = True,
) -> tuple[list[PaperBenchmarkResult], Path, Path, list[Path]]:
    """Run all JSSC silicon benchmarks, generate plots, and write reports."""
    specs = load_paper_benchmarks(yaml_path=yaml_path, paper_ids=paper_ids)
    results = [
        run_benchmark_for_paper(spec, output_dir, engines=engines)
        for spec in specs
    ]
    plot_paths = plot_benchmark_curves(results, output_dir) if generate_plots else []
    summary_path, report_path = write_benchmark_report(
        results,
        output_dir,
        plot_paths=plot_paths,
    )
    return results, summary_path, report_path, plot_paths
