# Bidirectional `bridge_vref` ↔ `voltage-reference-model` Verification Report

- **Overall Verdict:** **PASS** (Python: PASS, Spectre: PASS)
- **Presets Verified:** kuijk, banba, brokaw
- **Polynomial Order:** TC1..TC6

## Physical Architecture Note (Why Dropout Differs Slightly)

- `bgr-model` models supply dropout with a $C^\infty$ smooth limiter (`smooth_dropout`, $\sigma = 20\text{ mV}$) and a non-negative softplus ceiling ($V_{\text{ceil}} \ge 0\text{ V}$). At the exact knee $V_{DD} = V_{\text{ref}} + V_{\text{headroom}}$, this yields an analytical smooth-vs-hard-clamp offset of $\sigma \ln 2 \approx 13.86\text{ mV}$.
- `vref-model` models dropout with a piecewise hard clamp `if Vdd < VDD_MIN_V: min(V_dc, Vdd - V_HEADROOM_V)` without a 0 V rail floor. For presets where `vdd_dropout_start_v < V_headroom` (e.g. `banba`, $0.40\text{ V} < 0.55\text{ V}$), `vref-model` clamps linearly to $0.40 - 0.55 = -0.15\text{ V}$ while `bgr-model` stays non-negative.
- Across all other 6 benches (`temp`, `line`, `load`, `psrr`, `noise`, and POR-aligned `startup`), `bgr-model` and `vref-model` agree to sub-microvolt / sub-millidecibel precision, including live Cadence Spectre Verilog-A (`configurable_bgr.va` vs `configurable_vref.va`).

## Python 7-Bench Summary

| Preset | Temp Max Err | Line Max Err | Load Max Err | Dropout Knee Err (Above HR) | Dropout Full Err | PSRR Max Err | Noise Max Rel Err | Startup Aligned Err | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `kuijk` | 6.063e-09 V | 4.441e-16 V | 0.000e+00 V | 12.46 mV | 12.46 mV | 0.000e+00 dB | 0.000e+00 | 0.000e+00 V | PASS |
| `banba` | 4.851e-09 V | 1.225e-12 V | 0.000e+00 V | 13.81 mV | 150.01 mV | 3.745e-11 dB | 0.000e+00 | 0.000e+00 V | PASS |
| `brokaw` | 5.335e-09 V | 4.441e-16 V | 0.000e+00 V | 12.23 mV | 13.86 mV | 3.553e-15 dB | 0.000e+00 | 0.000e+00 V | PASS |

## Cadence Spectre Verilog-A Parity (`configurable_bgr.va` vs `configurable_vref.va`)

| Preset | Spectre Temp Max Err | Spectre Temp RMS Err | Spectre PSRR Max Err | Spectre PSRR RMS Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `kuijk` | 8.823e-07 V | 6.360e-07 V | 0.0000 dB | 0.0000 dB | PASS |
| `banba` | 7.264e-07 V | 5.238e-07 V | 0.0000 dB | 0.0000 dB | PASS |
| `brokaw` | 7.989e-07 V | 5.761e-07 V | 0.0000 dB | 0.0000 dB | PASS |

## Detailed Error Bounds — `kuijk` (`kuijk`)

| Bench | Pass | Gate | Key Metrics | Note |
| --- | --- | --- | --- | --- |
| `temp` | PASS | max_abs_err_v < 1.0e-6 V (1 uV) | `max_abs_err_v=6.063e-09`, `rms_err_v=1.858e-09`, `vref_at_t0_diff_v=1.136e-11`, `tc_box_bgr_ppm_per_k=14.69` | Order-6 Tsividis polynomial bridge |
| `line` | PASS | max_abs_err_v < 1.0e-6 V & line_reg_rel_err < 1e-4 | `max_abs_err_v=4.441e-16`, `rms_err_v=2.982e-16`, `line_reg_bgr_v_per_v=0.001`, `line_reg_vref_v_per_v=0.001` |  |
| `load` | PASS | max_abs_err_v < 1.0e-6 V & load_reg_rel_err < 1e-6 | `max_abs_err_v=0`, `rms_err_v=0`, `load_reg_bgr_v_per_a=10`, `load_reg_vref_v_per_a=10` |  |
| `dropout` | PASS | nominal < 0.1 mV; above-headroom knee <= 2*sigma*ln(2) (smooth vs hard clamp) | `max_abs_err_full_v=0.01246`, `rms_err_full_v=0.001249`, `max_abs_err_above_headroom_v=0.01246`, `max_abs_err_nominal_region_v=5.099e-06` | Expected architectural delta: bgr-model uses C-infinity smooth dropout (sigma=20 mV, knee delta ~sigma*ln2=13.86 mV, softplus >= 0 V floor) whereas vref-model uses piecewise hard clamp min(V_dc, VDD - V_headroom) without a 0 V floor below V_headroom. |
| `psrr` | PASS | max_abs_err_db < 1e-3 dB | `max_abs_err_db=0`, `rms_err_db=0`, `psrr_dc_bgr_db=60`, `psrr_dc_vref_db=60` |  |
| `noise` | PASS | max_rel_err < 1e-6 & integrated_noise_rel_err < 1e-6 | `max_rel_err=0`, `integrated_noise_bgr_v=7.906e-05`, `integrated_noise_vref_v=7.906e-05`, `integrated_noise_rel_err=0` |  |
| `startup` | PASS | por_aligned_err < 1e-6 V & t_settle_rel_err < 2% | `max_abs_err_por_aligned_v=0`, `rms_err_por_aligned_v=0`, `v_final_bgr_v=1.25`, `v_final_vref_v=1.25` | bgr-model holds output until por_release_s=20 us and measures t_settle relative to DC target after release; vref-model enables at t=0 and measures t_settle to v_final. |
| `spectre_temp` | PASS | max_abs_err_v < 1.0e-6 V (1 uV) | `max_abs_err_v=8.823e-07`, `rms_err_v=6.36e-07`, `vref_at_t0_bgr_sp_v=1.25`, `vref_at_t0_vref_sp_v=1.25` | Live Cadence Spectre: configurable_bgr.va vs configurable_vref.va |
| `spectre_psrr` | PASS | max_abs_err_db < 0.05 dB | `max_abs_err_db=8.735e-11`, `rms_err_db=8.707e-11`, `psrr_dc_bgr_sp_db=60`, `psrr_dc_vref_sp_db=60` | Live Cadence Spectre AC: configurable_bgr.va vs configurable_vref.va |

## Detailed Error Bounds — `banba` (`banba`)

| Bench | Pass | Gate | Key Metrics | Note |
| --- | --- | --- | --- | --- |
| `temp` | PASS | max_abs_err_v < 1.0e-6 V (1 uV) | `max_abs_err_v=4.851e-09`, `rms_err_v=1.487e-09`, `vref_at_t0_diff_v=9.088e-12`, `tc_box_bgr_ppm_per_k=25.27` | Order-6 Tsividis polynomial bridge |
| `line` | PASS | max_abs_err_v < 1.0e-6 V & line_reg_rel_err < 1e-4 | `max_abs_err_v=1.225e-12`, `rms_err_v=2.396e-13`, `line_reg_bgr_v_per_v=0.001778`, `line_reg_vref_v_per_v=0.001778` |  |
| `load` | PASS | max_abs_err_v < 1.0e-6 V & load_reg_rel_err < 1e-6 | `max_abs_err_v=0`, `rms_err_v=0`, `load_reg_bgr_v_per_a=20`, `load_reg_vref_v_per_a=20` |  |
| `dropout` | PASS | nominal < 0.1 mV; above-headroom knee <= 2*sigma*ln(2) (smooth vs hard clamp) | `max_abs_err_full_v=0.15`, `rms_err_full_v=0.02824`, `max_abs_err_above_headroom_v=0.01381`, `max_abs_err_nominal_region_v=5.633e-06` | Expected architectural delta: bgr-model uses C-infinity smooth dropout (sigma=20 mV, knee delta ~sigma*ln2=13.86 mV, softplus >= 0 V floor) whereas vref-model uses piecewise hard clamp min(V_dc, VDD - V_headroom) without a 0 V floor below V_headroom. |
| `psrr` | PASS | max_abs_err_db < 1e-3 dB | `max_abs_err_db=3.745e-11`, `rms_err_db=2.491e-11`, `psrr_dc_bgr_db=55`, `psrr_dc_vref_db=55` |  |
| `noise` | PASS | max_rel_err < 1e-6 & integrated_noise_rel_err < 1e-6 | `max_rel_err=0`, `integrated_noise_bgr_v=6.325e-05`, `integrated_noise_vref_v=6.325e-05`, `integrated_noise_rel_err=0` |  |
| `startup` | PASS | por_aligned_err < 1e-6 V & t_settle_rel_err < 2% | `max_abs_err_por_aligned_v=0`, `rms_err_por_aligned_v=0`, `v_final_bgr_v=0.6`, `v_final_vref_v=0.6` | bgr-model holds output until por_release_s=20 us and measures t_settle relative to DC target after release; vref-model enables at t=0 and measures t_settle to v_final. |
| `spectre_temp` | PASS | max_abs_err_v < 1.0e-6 V (1 uV) | `max_abs_err_v=7.264e-07`, `rms_err_v=5.238e-07`, `vref_at_t0_bgr_sp_v=0.6`, `vref_at_t0_vref_sp_v=0.6` | Live Cadence Spectre: configurable_bgr.va vs configurable_vref.va |
| `spectre_psrr` | PASS | max_abs_err_db < 0.05 dB | `max_abs_err_db=1.73e-10`, `rms_err_db=1.565e-10`, `psrr_dc_bgr_sp_db=55`, `psrr_dc_vref_sp_db=55` | Live Cadence Spectre AC: configurable_bgr.va vs configurable_vref.va |

## Detailed Error Bounds — `brokaw` (`brokaw`)

| Bench | Pass | Gate | Key Metrics | Note |
| --- | --- | --- | --- | --- |
| `temp` | PASS | max_abs_err_v < 1.0e-6 V (1 uV) | `max_abs_err_v=5.335e-09`, `rms_err_v=1.635e-09`, `vref_at_t0_diff_v=9.995e-12`, `tc_box_bgr_ppm_per_k=13.62` | Order-6 Tsividis polynomial bridge |
| `line` | PASS | max_abs_err_v < 1.0e-6 V & line_reg_rel_err < 1e-4 | `max_abs_err_v=4.441e-16`, `rms_err_v=2.998e-16`, `line_reg_bgr_v_per_v=0.0007943`, `line_reg_vref_v_per_v=0.0007943` |  |
| `load` | PASS | max_abs_err_v < 1.0e-6 V & load_reg_rel_err < 1e-6 | `max_abs_err_v=0`, `rms_err_v=0`, `load_reg_bgr_v_per_a=8`, `load_reg_vref_v_per_a=8` |  |
| `dropout` | PASS | nominal < 0.1 mV; above-headroom knee <= 2*sigma*ln(2) (smooth vs hard clamp) | `max_abs_err_full_v=0.01386`, `rms_err_full_v=0.001609`, `max_abs_err_above_headroom_v=0.01223`, `max_abs_err_nominal_region_v=5.217e-06` | Expected architectural delta: bgr-model uses C-infinity smooth dropout (sigma=20 mV, knee delta ~sigma*ln2=13.86 mV, softplus >= 0 V floor) whereas vref-model uses piecewise hard clamp min(V_dc, VDD - V_headroom) without a 0 V floor below V_headroom. |
| `psrr` | PASS | max_abs_err_db < 1e-3 dB | `max_abs_err_db=3.553e-15`, `rms_err_db=4.216e-16`, `psrr_dc_bgr_db=62`, `psrr_dc_vref_db=62` |  |
| `noise` | PASS | max_rel_err < 1e-6 & integrated_noise_rel_err < 1e-6 | `max_rel_err=0`, `integrated_noise_bgr_v=6.957e-05`, `integrated_noise_vref_v=6.957e-05`, `integrated_noise_rel_err=0` |  |
| `startup` | PASS | por_aligned_err < 1e-6 V & t_settle_rel_err < 2% | `max_abs_err_por_aligned_v=0`, `rms_err_por_aligned_v=0`, `v_final_bgr_v=1.223`, `v_final_vref_v=1.223` | bgr-model holds output until por_release_s=20 us and measures t_settle relative to DC target after release; vref-model enables at t=0 and measures t_settle to v_final. |
| `spectre_temp` | PASS | max_abs_err_v < 1.0e-6 V (1 uV) | `max_abs_err_v=7.989e-07`, `rms_err_v=5.761e-07`, `vref_at_t0_bgr_sp_v=1.223`, `vref_at_t0_vref_sp_v=1.223` | Live Cadence Spectre: configurable_bgr.va vs configurable_vref.va |
| `spectre_psrr` | PASS | max_abs_err_db < 0.05 dB | `max_abs_err_db=6.949e-11`, `rms_err_db=6.934e-11`, `psrr_dc_bgr_sp_db=62`, `psrr_dc_vref_sp_db=62` | Live Cadence Spectre AC: configurable_bgr.va vs configurable_vref.va |

## Generated `/dev-plot` Overlay SVGs

- `kuijk_temp_overlay.svg`
- `kuijk_line_overlay.svg`
- `kuijk_load_overlay.svg`
- `kuijk_dropout_overlay.svg`
- `kuijk_psrr_overlay.svg`
- `kuijk_noise_overlay.svg`
- `kuijk_startup_overlay.svg`
- `banba_temp_overlay.svg`
- `banba_line_overlay.svg`
- `banba_load_overlay.svg`
- `banba_dropout_overlay.svg`
- `banba_psrr_overlay.svg`
- `banba_noise_overlay.svg`
- `banba_startup_overlay.svg`
- `brokaw_temp_overlay.svg`
- `brokaw_line_overlay.svg`
- `brokaw_load_overlay.svg`
- `brokaw_dropout_overlay.svg`
- `brokaw_psrr_overlay.svg`
- `brokaw_noise_overlay.svg`
- `brokaw_startup_overlay.svg`
