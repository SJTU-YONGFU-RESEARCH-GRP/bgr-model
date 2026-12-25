# bgr-model

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-green?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.4.0-blue?logo=semver&logoColor=white)](CHANGELOG.md)
[![Verilog-A](https://img.shields.io/badge/HDL-Verilog--A-00599C)](#veriloga-macromodel-configurable_bgrva)
[![Simulators](https://img.shields.io/badge/simulators-Python%20%7C%20ngspice%20%7C%20Spectre-blueviolet)](#multi-engine-workflow)
[![Benches](https://img.shields.io/badge/benches-10-orange)](#scripts-and-cli)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](#development)

**Physics-based on-chip Bandgap Reference (BGR) macromodel** with one shared analytical equation set across **Python**, **ngspice**, and **Cadence Spectre** (Verilog-A) — zero replay across all **10 benches** (7 core + 3 BGR-specific).

Built to the `datasheet-lab` model template with first-principles silicon bandgap physics, `bgr-model` models:

- **Tsividis $V_{BE}(T)$ physical curvature** ($V_{G0}, V_{BE0}, \eta, \alpha$) + **2nd-order curvature compensation** (`curv_comp_gain`) + **quadratic resistor `R_TC2`** + **finite parasitic BJT $\beta(T)$** base-current drop
- **Four topology presets**: conventional **Kuijk (~1.25 V, 3.3 V rail)**, current-mode **Banba (~0.60 V, 1.8 V rail, generic 180 nm CMOS textbook parameters)**, classic **Brokaw (~1.22 V, 3.3 V rail, `PTAT_GAIN_MULT=2`)**, and curvature-compensated **Malcovati (~1.0 V, `TC ≈ 1.37 ppm/K`)**
- **BJT emitter area ratio $N$**, **op-amp offset amplification $(1 + M_{\text{eff}})V_{OS}$**, and **physical `IPTAT/ICTAT/IBIAS` branch** (companion 6-pin `configurable_bgr_ibias`)
- **7-bit passive `R3out` trim** (`code = 0..127`, center `64`, optional bowing INL/DNL)
- **Feedback loop stability** (`configurable_bgr_loop`, negative-feedback return ratio $T = -V_{\text{ret}}/V_{\text{inj}}$, unwrapped phase, UGF/PM/GM)
- **Monte Carlo mismatch & PVT envelope** (BJT area + op-amp $V_{OS}$ + resistor ratio, pre/post 7-bit trim $\sigma$ + post-trim full-temp TC, TT/FF/SS/FS/SF corner × VDD × T envelope via `scripts/run_pvt.py`)
- **Silicon literature benchmarks & bidirectional `bridge_vref` verification**: JSSC 1974 (Brokaw), 1999 (Banba), and 2001 (Malcovati, `7.96 ppm/K` with P1 curvature comp) at `0.0000%` 3-engine parity, plus live 7-bench + Spectre `.va` parity against `datasheet-lab` `voltage-reference-model` (`<= 6.06 nV` temp residual)
- **Two-path device-level physical noise (`mode="physical"`)**: decomposes loop-filtered ($f_{bw,\text{loop}}$) and direct output paths across op-amp white+1/f, $R_1/R_2/R_{3,\text{out}}$ thermal, BJT $r_e$/$R_B$/finite-$\beta$ shot, and mirror white+1/f (`NOISE_TOPO_MODE` 0/1/2) with `<= 0.1%` 3-engine parity and per-source `PhysicalNoiseBreakdown`
- **5-pin `configurable_bgr.va`** (`vref`, `vdd`, `vss`, `en`, `por`) + **6-pin `configurable_bgr_ibias`** with behavioral or two-path physical noise, strictly biproper AC-only PSRR, `analysis("tran")`-gated POR startup & deadlock escape, and $C^\infty$ smooth dropout.

## Installation

```bash
uv venv --python python3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
```

## Quick start

```python
from bgr_model import (
    banba_0v6_preset,
    brokaw_1v22_preset,
    export_vref_json,
    kuijk_1v25_preset,
    simulate_mismatch,
    simulate_stability,
    simulate_temp_sweep,
)

kuijk = kuijk_1v25_preset()
banba = banba_0v6_preset()
brokaw = brokaw_1v22_preset()

t_res = simulate_temp_sweep(brokaw)
s_res = simulate_stability(banba)
m_res = simulate_mismatch(banba)
print(f"Brokaw Vref(27C)={t_res['vref_at_t0_v']:.6f} V, TC={t_res['tc_box_ppm_per_k']:.2f} ppm/K")
print(f"Banba UGF={s_res['ugf_hz']*1e-6:.2f} MHz, PM={s_res['phase_margin_deg']:.2f} deg, GM={s_res['gain_margin_db']:.2f} dB")
print(f"Banba MC32 sigma: {m_res['sigma_untrimmed_mv']:.2f} mV -> {m_res['sigma_trimmed_mv']:.3f} mV")
```

## Verilog-A macromodel (`configurable_bgr.va`)

Primary 5-pin port interface: `configurable_bgr(vref, vdd, vss, en, por)` and companion open-loop stability module `configurable_bgr_loop(vret, vinj, vss)` in [veriloga/configurable_bgr.va](veriloga/configurable_bgr.va).
Detailed equations are documented in [docs/MODEL.md](docs/MODEL.md).

## Scripts and CLI

Run individual benches with `--preset kuijk|banba|brokaw` and `--simulator python|ngspice|spectre`:

```bash
.venv/bin/python scripts/run_temp_sweep.py --preset brokaw --simulator python --output-dir outputs/python
.venv/bin/python scripts/run_trim.py --preset banba --simulator ngspice --output-dir outputs/ngspice
.venv/bin/python scripts/run_stability.py --preset kuijk --simulator spectre --output-dir outputs/spectre
.venv/bin/python scripts/run_mismatch.py --preset banba --simulator python --output-dir outputs/python
.venv/bin/python scripts/run_noise.py --preset kuijk --noise-mode physical --simulator spectre --output-dir outputs/spectre
.venv/bin/python -m bgr_model.bridge_vref --preset kuijk --output outputs/vref_kuijk.json
```

## Multi-engine workflow

Run all **10 benches** (`temp`, `line`, `load`, `dropout`, `psrr`, `noise`, `startup`, `trim`, `stability`, `mismatch`) across all three engines and presets, enforce **`<= 0.1%`** parity across all 24 tracked metrics, and generate `/dev-plot` SVG overlays:

```bash
./scripts/run_all_simulations.sh --preset all --output-root outputs
```

## Simulation results (3-Preset × 10-Bench × 3-Engine Parity `<= 0.1%`)

All **24 tracked scalar metrics** pass **`<= 0.1%`** parity across Python, native ngspice (zero replay), and Cadence Spectre Verilog-A (zero replay) on all three presets:

- **Kuijk (~1.25 V):** 24/24 PASS, max relative error **`0.0016%`** ([outputs/kuijk/COMPARE_REPORT.md](outputs/kuijk/COMPARE_REPORT.md))
- **Banba (~0.60 V):** 24/24 PASS, max relative error **`0.0014%`** ([outputs/banba/COMPARE_REPORT.md](outputs/banba/COMPARE_REPORT.md))
- **Brokaw (~1.22 V):** 24/24 PASS, max relative error **`0.0016%`** ([outputs/brokaw/COMPARE_REPORT.md](outputs/brokaw/COMPARE_REPORT.md))
- **JSSC Silicon Benchmarks (Banba'99 / Brokaw'74 / Malcovati'01):** 3/3 PASS, `0.0000%` 3-engine parity ([outputs/benchmarks/BENCHMARK_REPORT.md](outputs/benchmarks/BENCHMARK_REPORT.md))
- **Bidirectional `bridge_vref` ↔ `voltage-reference-model`:** 3/3 presets PASS, `<= 6.06 nV` temp residual ([outputs/bridge_verify/BRIDGE_VERIFY_REPORT.md](outputs/bridge_verify/BRIDGE_VERIFY_REPORT.md))
- **Two-path Physical Noise (`mode="physical"`):** 4 presets + mirror-Q3 + 125 °C + sub-1 Hz pole + narrow-BW verified `<= 0.1%` across Python, ngspice, and Cadence Spectre Verilog-A (`100/100` pytest passing)

| Metric | Python | ngspice | Spectre | Max Rel Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `temp.vref_at_t0_v` | `1.24997 V` | `1.24997 V` | `1.24997 V` | `0.0000%` | PASS |
| `temp.tc_box_ppm_per_k` | `14.6894 ppm/K` | `14.6894 ppm/K` | `14.6894 ppm/K` | `0.0000%` | PASS |
| `line.line_reg_v_per_v` | `1.000 mV/V` | `1.000 mV/V` | `1.000 mV/V` | `0.0000%` | PASS |
| `line.vref_at_vdd_nom_v` | `1.24998 V` | `1.24998 V` | `1.24998 V` | `0.0000%` | PASS |
| `load.load_reg_v_per_a` | `10.00 Ω` | `10.00 Ω` | `10.00 Ω` | `0.0000%` | PASS |
| `dropout.vdd_dropout_v` | `1.61165 V` | `1.61165 V` | `1.61165 V` | `0.0000%` | PASS |
| `dropout.dropout_v` | `0.36168 V` | `0.36168 V` | `0.36168 V` | `0.0000%` | PASS |
| `psrr.psrr_dc_db` | `60.00 dB` | `60.00 dB` | `60.00 dB` | `0.0000%` | PASS |
| `psrr.psrr_1khz_db` | `56.99 dB` | `56.99 dB` | `56.99 dB` | `0.0000%` | PASS |
| `psrr.psrr_1mhz_db` | `20.04 dB` | `20.04 dB` | `20.04 dB` | `0.0000%` | PASS |
| `noise.en_white_v_per_sqrt_hz` | `25.00 nV/√Hz` | `25.00 nV/√Hz` | `25.00 nV/√Hz` | `0.0000%` | PASS |
| `noise.flicker_corner_hz` | `64.05 Hz` | `64.05 Hz` | `64.05 Hz` | `0.0000%` | PASS |
| `noise.integrated_noise_v` | `79.06 µV_rms` | `79.06 µV_rms` | `79.06 µV_rms` | `0.0000%` | PASS |
| `startup.vref_final_v` | `1.24989 V` | `1.24989 V` | `1.24989 V` | `0.0000%` | PASS |
| `startup.t_settle_s` | `345.39 µs` | `345.39 µs` | `345.39 µs` | `0.0016%` | PASS |
| `trim.vref_center_v` | `1.24998 V` | `1.24998 V` | `1.24998 V` | `0.0000%` | PASS |
| `trim.trim_span_v` | `0.12500 V` | `0.12500 V` | `0.12500 V` | `0.0000%` | PASS |
| `trim.step_mean_mv` | `0.98423 mV` | `0.98423 mV` | `0.98423 mV` | `0.0000%` | PASS |
| `stability.loop_gain_dc_db` | `70.00 dB` | `70.00 dB` | `70.00 dB` | `0.0000%` | PASS |
| `stability.ugf_hz` | `2.6955 MHz` | `2.6955 MHz` | `2.6955 MHz` | `0.0000%` | PASS |
| `stability.phase_margin_deg` | `52.92°` | `52.92°` | `52.92°` | `0.0000%` | PASS |
| `stability.gain_margin_db` | `19.41 dB` | `19.41 dB` | `19.41 dB` | `0.0000%` | PASS |
| `mismatch.sigma_untrimmed_mv` | `8.5487 mV` | `8.5487 mV` | `8.5487 mV` | `0.0000%` | PASS |
| `mismatch.sigma_trimmed_mv` | `0.2823 mV` | `0.2823 mV` | `0.2823 mV` | `0.0000%` | PASS |

Full report: [outputs/COMPARE_REPORT.md](outputs/COMPARE_REPORT.md) · Overlay plots: `outputs/compare/*.svg`.

## Project layout

```text
bgr-model/
├── pyproject.toml
├── README.md / CHANGELOG.md / LICENSE / .gitignore
├── docs/
│   ├── MODEL.md
│   ├── bench_spec.md
│   └── golden_metrics.yaml
├── veriloga/
│   └── configurable_bgr.va      # configurable_bgr (5-pin) + configurable_bgr_loop
├── testbench/
│   ├── ngspice/                 # README.md + 10 runnable .cir decks
│   └── spectre/                 # README.md + 10 runnable .scs decks
├── src/bgr_model/               # physics, core, 10 benches, bridge_vref, ngspice/spectre engines
├── scripts/                     # 10 run_*.py, compare_engines.py, plot_overlay.py, run_all_simulations.sh
└── tests/                       # unit, P1, bench CLI, native engine, POR deadlock escape, report tests
```

## Development

```bash
.venv/bin/pytest -q && .venv/bin/ruff check src tests scripts
```

## License

Creative Commons Attribution 4.0 International — see [LICENSE](LICENSE).
