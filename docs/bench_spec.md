# Testbench Specification (`bgr-model`)

Self-contained bench definitions for **`bgr-model`** (v0.2.0, P1 release). Equations follow [MODEL.md](MODEL.md).

## True three-engine rule (zero replay)

Each engine (**python**, **ngspice**, **spectre**) executes its **own** native implementation of [MODEL.md](MODEL.md) and parses its own simulation output into the shared scalar metric extractors:

- **python:** evaluates analytical equations in `src/bgr_model/`.
- **ngspice:** executes batch SPICE netlists (`testbench/ngspice/*.cir`) and parses `.wrdata` / `op` outputs (real DC/tran/noise and complex AC) — **zero Python replay**.
- **spectre:** executes Cadence Spectre (`+mt=1 -format psfascii`, 60 s default timeout) on `veriloga/configurable_bgr.va` (`testbench/spectre/*.scs`), parses PSFASCII outputs, and automatically cleans up `*ahdlSimDB*` directories — **zero Python replay**.

`scripts/compare_engines.py --check-parity` enforces `<= 0.1%` relative spread against the Python reference across all **24 tracked metrics** (15 P0 core + 9 P1 BGR-specific).

## Engine support matrix (10 benches)

| Bench | Script | python | ngspice | spectre |
| --- | --- | --- | --- | --- |
| Temperature coefficient | `run_temp_sweep.py` | Full | Native `.dc temp` (`temper`) | Native VA `dc param=temp` |
| Line regulation | `run_line_reg.py` | Full | Native `.dc Vdd` | Native VA `dc param=vdd_sweep` |
| Load regulation | `run_load_reg.py` | Full | Native `.dc Iload` | Native VA `dc param=iload_sweep` |
| Smooth dropout | `run_dropout.py` | Full | Native `.dc Vdd` (softmin/softmax) | Native VA `dc param=vdd_sweep` |
| AC PSRR | `run_psrr.py` | Full | Native `.ac dec` (RC + E-source cascade) | Native VA `ac` (`laplace_nd`) |
| Output noise | `run_noise.py` | Full | Native `.noise` (thermal R + `r` `kf/af/ef`) | Native VA `noise` (`n_noi`) |
| POR startup | `run_startup.py` | Full | Native `.tran` (POR PWL + RC ODE) | Native VA `tran` (`analysis("tran")`) |
| **7-bit `R3out` trim** | `run_trim.py` | Full | Native `.dc Vcode 0 127 1` | Native VA `dc param=trim_code_sweep` |
| **Loop stability** | `run_stability.py` | Full | Native `.ac dec` (`Vret/Vinj = -T(s)`) | Native VA `configurable_bgr_loop` `ac` |
| **Monte Carlo mismatch** | `run_mismatch.py` | Full | Native 2-pass parallel-bank `op` | Native 2-pass parallel-bank VA `dc` |

## Metrics (`bgr_metrics.json`)

| Section | Scalar metrics | CSV / SVG outputs |
| --- | --- | --- |
| `temp` | `vref_at_t0_v`, `tc_box_ppm_per_k`, `curvature_span_v`, `vref_min_v`, `vref_max_v` | `temp_sweep.csv`, `temp_sweep.svg`, `TEMP_REPORT.md` |
| `line` | `line_reg_v_per_v`, `line_reg_ppm_per_v`, `vref_at_vdd_nom_v` | `line_reg.csv`, `line_reg.svg`, `LINE_REG_REPORT.md` |
| `load` | `load_reg_v_per_a`, `r_out_measured_ohm`, `vref_no_load_v` | `load_reg.csv`, `load_reg.svg`, `LOAD_REG_REPORT.md` |
| `dropout` | `vref_nominal_v`, `vdd_dropout_v`, `dropout_v` | `dropout_sweep.csv`, `dropout_sweep.svg`, `DROPOUT_REPORT.md` |
| `psrr` | `psrr_dc_db`, `psrr_1khz_db`, `psrr_1mhz_db`, `psrr_min_db` | `psrr.csv`, `psrr.svg`, `PSRR_REPORT.md` |
| `noise` | `en_1hz_v_per_sqrt_hz`, `en_white_v_per_sqrt_hz`, `flicker_corner_hz`, `integrated_noise_v` | `noise_spectrum.csv`, `noise_spectrum.svg`, `NOISE_REPORT.md` |
| `startup` | `vref_final_v`, `t_por_release_s`, `t_settle_s`, `overshoot_v` | `startup_waveform.csv`, `startup_waveform.svg`, `STARTUP_REPORT.md` |
| `trim` | `vref_code0_v`, `vref_center_v`, `vref_code_max_v`, `trim_span_v`, `step_mean_mv`, `step_min_mv`, `step_max_mv`, `dnl_max_lsb`, `inl_max_lsb`, `is_monotonic` | `trim_sweep.csv`, `trim_sweep.svg`, `trim_linearity.svg`, `TRIM_REPORT.md` |
| `stability` | `loop_gain_dc_db`, `ugf_hz`, `phase_margin_deg`, `f_180_hz`, `gain_margin_db`, `is_stable`, `sign_convention` | `stability.csv`, `stability_gain.svg`, `stability_phase.svg`, `STABILITY_REPORT.md` |
| `mismatch` | `n_samples`, `seed`, `mean_untrimmed_v`, `mean_trimmed_v`, `sigma_untrimmed_mv`, `sigma_trimmed_mv`, `sigma_reduction_ratio`, `within_3mv_untrimmed`, `within_3mv_trimmed`, `passes_sigma_gate`, `passes_window_gate` | `mismatch_mc.csv`, `mismatch_hist.svg`, `mismatch_samples.svg`, `MISMATCH_REPORT.md` |

## Parity tolerances (`compare_engines.py`)

All **24 tracked metrics** (15 P0 core metrics plus `trim.vref_center_v`, `trim.trim_span_v`, `trim.step_mean_mv`, `stability.loop_gain_dc_db`, `stability.ugf_hz`, `stability.phase_margin_deg`, `stability.gain_margin_db`, `mismatch.sigma_untrimmed_mv`, `mismatch.sigma_trimmed_mv`) are checked against the Python reference with default **0.1%** relative tolerance (`--rtol 0.001`).

## Shared CLI flags

| Flag | Default | Description |
| --- | --- | --- |
| `--preset` | `kuijk` | Topology preset: `kuijk` (~1.25 V), `banba` (~0.6 V), or `brokaw` (~1.22 V) |
| `--simulator` | `python` | Engine: `python`, `ngspice`, or `spectre` |
| `--output-dir` | `outputs/python` | Destination directory for CSV, SVG, JSON, and logs |
| `--trim-code` | `64` | 7-bit `R3out` trim code (`0..127`, center = `64`) |
| `--trim-bow-frac` | `0.0` | Optional quadratic bowing fraction for non-ideal trim INL/DNL |
| `--vos-v` | preset | Systematic op-amp offset $V_{OS}$ (V) |
| `--n-area-ratio` | `8.0` | BJT emitter area ratio $N$ |
| `--ideal` | off | Zero offset and noise |
| `--samples` / `--seed` | `32` / `42` | (`run_mismatch.py`) Monte Carlo sample count and PRNG seed |
| `--loop-gain-dc-db`, `--loop-p1-hz`, `--loop-p2-hz`, `--loop-p3-hz`, `--loop-z1-hz` | preset | (`run_stability.py`) Feedback loop gain, poles, and LHP zero |
