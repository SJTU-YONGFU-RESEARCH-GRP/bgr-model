"""P2 tests: JSSC silicon literature benchmarks & bidirectional bridge_vref verification."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from bgr_model.benchmarks import (
    DEFAULT_BENCHMARKS_YAML,
    build_bgr_config_from_dict,
    load_paper_benchmarks,
    load_paper_benchmarks_raw,
    run_all_paper_benchmarks,
)
from bgr_model.bridge_verify import (
    DEFAULT_PRESETS,
    SHARED_PYTHON_BENCHES,
    configurable_vref_va_path,
    render_vref_spectre_deck,
    run_bridge_verification,
    vref_model_available,
)
from bgr_model.bridge_vref import DEFAULT_VREF_MODEL_SRC, to_vref_config
from bgr_model.config import BgrTopology, get_preset


def test_paper_benchmarks_yaml_schema_and_citations() -> None:
    """YAML defines all 3 JSSC papers with full bibliographic metadata and gates."""
    raw = load_paper_benchmarks_raw(DEFAULT_BENCHMARKS_YAML)
    assert raw["schema"] == "bgr_model.paper_benchmarks.v1"
    expected_ids = {"banba_jssc1999", "brokaw_jssc1974", "malcovati_jssc2001"}
    assert set(raw["benchmarks"].keys()) == expected_ids

    specs = load_paper_benchmarks(DEFAULT_BENCHMARKS_YAML)
    assert {s.paper_id for s in specs} == expected_ids
    by_id = {s.paper_id: s for s in specs}

    # Verify full bibliographic fields on every benchmark
    for spec in specs:
        cit = spec.citation
        for req_key in ("authors", "title", "journal", "volume", "number", "pages", "year", "doi"):
            assert cit.get(req_key), f"{spec.paper_id} missing citation.{req_key}"
        assert spec.published_specs.get("vref_nom_v", 0.0) > 0.0
        assert spec.acceptance_gates.get("vref_nom_v", 0.0) > 0.0

    # Topology & physics sanity
    assert by_id["banba_jssc1999"].config.topology == BgrTopology.BANBA
    assert by_id["banba_jssc1999"].config.vdd_nom_v == pytest.approx(1.2)
    assert by_id["banba_jssc1999"].config.iq_a == pytest.approx(2.2e-6)

    assert by_id["brokaw_jssc1974"].config.topology == BgrTopology.BROKAW
    assert by_id["brokaw_jssc1974"].config.ptat_gain_mult == pytest.approx(2.0)
    assert by_id["brokaw_jssc1974"].config.n_area_ratio == pytest.approx(8.0)

    assert by_id["malcovati_jssc2001"].config.vdd_nom_v == pytest.approx(1.0)


def test_unknown_config_keys_rejected_strictly() -> None:
    """Known P1 fields apply cleanly; unknown/misspelled keys raise ValueError strictly."""
    specs = {s.paper_id: s for s in load_paper_benchmarks()}
    malc = specs["malcovati_jssc2001"]
    assert malc.curvature_comp_available is True
    assert "curv_comp_gain" in malc.applied_p1_fields

    # Misspelled curvature-comp or sweep/noise keys must fail loudly (no silent downgrade)
    with pytest.raises(ValueError, match="Unknown BgrConfig configuration key"):
        build_bgr_config_from_dict(
            {
                "topology": "banba",
                "out_scale": 0.45,
                "vdd_nom_v": 1.2,
                "curv_comp_gian": 0.6,
            }
        )
    with pytest.raises(ValueError, match="Unknown BenchSweepConfig configuration key"):
        build_bgr_config_from_dict(
            {
                "topology": "banba",
                "out_scale": 0.45,
                "vdd_nom_v": 1.2,
                "sweep": {"temp_start_c": 0.0, "temp_stop_c": 80.0, "bad_flag": True},
            }
        )
    with pytest.raises(ValueError, match="Unknown BgrNoiseConfig configuration key"):
        build_bgr_config_from_dict(
            {
                "topology": "banba",
                "out_scale": 0.45,
                "vdd_nom_v": 1.2,
                "noise": {"en_white_v_per_sqrt_hz": 30.0e-9, "bad_knob": 1.0},
            }
        )


def test_single_engine_parity_marked_not_run(tmp_path: Path) -> None:
    """Running 1 engine records parity_status='NOT_RUN' and parity_passed=False (no false PASS)."""
    results, _, report_path, _ = run_all_paper_benchmarks(
        tmp_path / "single_eng",
        engines=("python",),
        paper_ids=("malcovati_jssc2001",),
        generate_plots=False,
    )
    assert len(results) == 1
    assert results[0].all_gates_passed is True
    assert results[0].parity_status == "NOT_RUN"
    assert results[0].parity_passed is False
    report = report_path.read_text(encoding="utf-8")
    assert "NOT_RUN" in report
    assert "3-Engine Parity" not in report


def test_three_paper_benchmarks_python_and_ngspice(tmp_path: Path) -> None:
    """All 3 JSSC paper benchmarks pass acceptance gates and Python/ngspice parity."""
    engines: tuple[str, ...] = ("python", "ngspice") if shutil.which("ngspice") else ("python",)
    results, summary_path, report_path, plot_paths = run_all_paper_benchmarks(
        tmp_path / "benchmarks",
        engines=engines,
        generate_plots=True,
    )
    assert len(results) == 3
    for res in results:
        assert res.all_gates_passed, f"{res.spec.paper_id} failed gates: {res.gates}"
        if len(engines) >= 2:
            assert res.parity_status == "PASS"
            assert res.parity_passed, f"{res.spec.paper_id} failed parity: {res.parity_rows}"
        else:
            assert res.parity_status == "NOT_RUN"
            assert res.parity_passed is False
        assert res.passed

    assert summary_path.is_file()
    assert report_path.is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["overall_passed"] is True
    assert set(payload["papers"].keys()) == {
        "banba_jssc1999",
        "brokaw_jssc1974",
        "malcovati_jssc2001",
    }
    # 5 benches x 3 papers + 1 cross-paper drift overlay = 16 standalone SVGs
    assert len(plot_paths) == 16
    assert all(p.is_file() and p.stat().st_size > 100 for p in plot_paths)


@pytest.mark.skipif(
    not vref_model_available(DEFAULT_VREF_MODEL_SRC),
    reason="sibling voltage-reference-model/src not present",
)
def test_bidirectional_bridge_vref_all_three_presets_python(tmp_path: Path) -> None:
    """Live bidirectional bridge verification across kuijk/banba/brokaw on all 7 benches."""
    results, json_path, md_path, plot_paths = run_bridge_verification(
        tmp_path / "bridge_verify",
        presets=DEFAULT_PRESETS,
        poly_order=6,
        run_spectre=False,
        generate_plots=True,
    )
    assert len(results) == 3
    for res in results:
        assert set(res.python_benches.keys()) == set(SHARED_PYTHON_BENCHES)
        assert res.python_passed, f"{res.preset} failed python bridge parity"
        assert res.spectre_status == "SKIPPED"
        assert res.spectre_passed is False
        assert res.python_benches["temp"].metrics["max_abs_err_v"] < 1.0e-6
        assert res.python_benches["line"].metrics["max_abs_err_v"] < 1.0e-6
        assert res.python_benches["load"].metrics["max_abs_err_v"] < 1.0e-6
        assert res.python_benches["psrr"].metrics["max_abs_err_db"] < 1.0e-3
        assert res.python_benches["noise"].metrics["max_rel_err"] < 1.0e-6
        assert res.python_benches["startup"].metrics["max_abs_err_por_aligned_v"] < 1.0e-6
        # Dropout differs near smooth knee (sigma*ln2 ~ 13.86 mV) but matches tightly above knee
        assert res.python_benches["dropout"].metrics["max_abs_err_nominal_region_v"] < 1.0e-4
        assert "smooth" in res.python_benches["dropout"].note.lower()

    assert json_path.is_file()
    assert md_path.is_file()
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["overall_passed"] is True
    assert summary["spectre_status"] == "SKIPPED"
    assert len(plot_paths) == 21
    assert all(p.is_file() and p.stat().st_size > 100 for p in plot_paths)

    with pytest.raises(ValueError, match="presets must be non-empty"):
        run_bridge_verification(tmp_path / "empty", presets=(), run_spectre=False)


def test_r1_review_edge_case_regressions() -> None:
    """Regressions for R1 #11 (dropout trim), #12 (sweep bounds), #13 (r_fac), #14 (neg LR)."""
    from dataclasses import replace

    from bgr_model import (
        BenchSweepConfig,
        dc_vref,
        i_ptat_at_t,
        kuijk_1v25_preset,
        line_transfer,
    )
    from bgr_model.mismatch import (
        apply_mismatch_draw,
        generate_mismatch_draws,
        select_optimal_trim_code,
    )

    # #11: Dropout-aware trim selection at VDD=1.6 V picks optimal code (< 0.5 mV)
    k_do = replace(kuijk_1v25_preset(), vdd_nom_v=1.6)
    draw0 = generate_mismatch_draws(k_do, n_samples=4, seed=42)[0]
    v_target = dc_vref(replace(k_do, trim_code=k_do.trim_center_code))
    v_untrim = dc_vref(apply_mismatch_draw(k_do, draw0, trim_code=k_do.trim_center_code))
    code_opt = select_optimal_trim_code(k_do, v_untrim, v_target)
    err_opt_mv = abs(dc_vref(apply_mismatch_draw(k_do, draw0, trim_code=code_opt)) - v_target) * 1e3
    best_bruteforce_mv = min(
        abs(dc_vref(apply_mismatch_draw(k_do, draw0, trim_code=c)) - v_target) * 1e3
        for c in range(1 << k_do.trim_bits)
    )
    assert err_opt_mv == pytest.approx(best_bruteforce_mv, abs=1e-9)
    assert err_opt_mv < 0.5

    # #12: Reversed or zero-span temperature sweeps are rejected
    with pytest.raises(ValueError, match="temp_stop_c"):
        BenchSweepConfig(temp_start_c=125.0, temp_stop_c=-40.0)
    with pytest.raises(ValueError, match="temp_stop_c"):
        BenchSweepConfig(temp_start_c=27.0, temp_stop_c=27.0)

    # #13: Out-of-window temperature crossing r1_fac <= 0 raises ValueError
    cfg_neg_r = replace(
        kuijk_1v25_preset(),
        r1_tc_ppm_per_k=-9000.0,
        r2_tc_ppm_per_k=-9000.0,
        r3_tc_ppm_per_k=-9000.0,
    )
    with pytest.raises(ValueError, match="R1 temperature factor"):
        i_ptat_at_t(273.15 + 150.0, cfg_neg_r)

    # #14: Negative line regulation preserves sign when psrr_dc_db == 0
    cfg_neg_lr = replace(kuijk_1v25_preset(), psrr_dc_db=0.0, line_reg_v_per_v=-1.0e-3)
    import numpy as np

    h = line_transfer(cfg_neg_lr, np.array([1.0, 1.0e6]))
    assert np.real(h[0]) < 0.0
    assert abs(abs(h[1]) - 0.1) < 1.0e-2


@pytest.mark.skipif(
    not vref_model_available(DEFAULT_VREF_MODEL_SRC),
    reason="sibling voltage-reference-model/src not present",
)
def test_render_vref_spectre_decks_syntax() -> None:
    """Spectre decks for configurable_vref.va render cleanly for temp_sweep and psrr."""
    va = configurable_vref_va_path(DEFAULT_VREF_MODEL_SRC)
    assert va.is_file()
    vcfg = to_vref_config(get_preset("kuijk"), poly_order=6)

    temp_deck = render_vref_spectre_deck(vcfg, bench="temp_sweep", va_path=va)
    assert 'ahdl_include "' in temp_deck
    assert "configurable_vref" in temp_deck
    assert "dc1 dc param=temp" in temp_deck
    assert "+ TC6_V_PER_C6=" in temp_deck

    psrr_deck = render_vref_spectre_deck(vcfg, bench="psrr", va_path=va)
    assert "ac1 ac start=" in psrr_deck
    assert "Vdd (vdd 0) vsource dc=" in psrr_deck and "mag=1.0" in psrr_deck
