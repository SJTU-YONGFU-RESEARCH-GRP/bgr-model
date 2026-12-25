# bgr-model — ngspice (native behavioral SPICE)

- **Engine:** `ngspice`
- **Generated:** 2026-12-25 11:01:08 UTC
- **Output directory:** `ngspice/`

## Bench reports

- [DROPOUT](DROPOUT_REPORT.md)
- [LINE REG](LINE_REG_REPORT.md)
- [LOAD REG](LOAD_REG_REPORT.md)
- [MISMATCH](MISMATCH_REPORT.md)
- [NOISE](NOISE_REPORT.md)
- [PSRR](PSRR_REPORT.md)
- [STABILITY](STABILITY_REPORT.md)
- [STARTUP](STARTUP_REPORT.md)
- [TEMP](TEMP_REPORT.md)
- [TRIM](TRIM_REPORT.md)

## Figures

![Temperature coefficient (Tsividis curvature)](temp_sweep.svg)

*Temperature coefficient (Tsividis curvature)*

![DC line regulation](line_reg.svg)

*DC line regulation*

![DC load regulation](load_reg.svg)

*DC load regulation*

![Smooth dropout characterization](dropout_sweep.svg)

*Smooth dropout characterization*

![AC PSRR vs frequency](psrr.svg)

*AC PSRR vs frequency*

![Output noise spectrum](noise_spectrum.svg)

*Output noise spectrum*

![POR-gated startup transient](startup_waveform.svg)

*POR-gated startup transient*

![7-bit R3out digital trim curve](trim_sweep.svg)

*7-bit R3out digital trim curve*

![7-bit R3out trim INL / DNL](trim_linearity.svg)

*7-bit R3out trim INL / DNL*

![Feedback loop gain magnitude](stability_gain.svg)

*Feedback loop gain magnitude*

![Feedback loop unwrapped phase](stability_phase.svg)

*Feedback loop unwrapped phase*

![Monte Carlo mismatch histogram (pre vs post trim)](mismatch_hist.svg)

*Monte Carlo mismatch histogram (pre vs post trim)*

![Per-sample mismatch suppression](mismatch_samples.svg)

*Per-sample mismatch suppression*

## Cross-engine comparison

See [COMPARE_REPORT.md](../COMPARE_REPORT.md) (default **0.1%** relative tolerance vs Python).

## Combined metrics

### Temp

| Metric | Value |
| --- | --- |
| `curvature_span_v` | 0.00274783 |
| `source` | ngspice |
| `tc_box_ppm_per_k` | 13.6248 |
| `vref_at_t0_v` | 1.22308 |
| `vref_max_v` | 1.22308 |
| `vref_min_v` | 1.22034 |

### Line

| Metric | Value |
| --- | --- |
| `line_reg_ppm_per_v` | 649.447 |
| `line_reg_v_per_v` | 0.000794328 |
| `source` | ngspice |
| `vref_at_vdd_nom_v` | 1.22308 |

### Load

| Metric | Value |
| --- | --- |
| `load_reg_v_per_a` | 8 |
| `r_out_measured_ohm` | 8 |
| `source` | ngspice |
| `vref_no_load_v` | 1.22308 |

### Dropout

| Metric | Value |
| --- | --- |
| `dropout_v` | 0.410923 |
| `source` | ngspice |
| `vdd_dropout_v` | 1.63401 |
| `vref_nominal_v` | 1.22308 |

### Psrr

| Metric | Value |
| --- | --- |
| `psrr_1khz_db` | 60.4033 |
| `psrr_1mhz_db` | 24.0003 |
| `psrr_dc_db` | 62 |
| `psrr_min_db` | 23.9388 |
| `source` | ngspice |

### Noise

| Metric | Value |
| --- | --- |
| `en_1hz_v_per_sqrt_hz` | 1.81339e-07 |
| `en_white_v_per_sqrt_hz` | 2.20001e-08 |
| `flicker_corner_hz` | 67.1156 |
| `integrated_noise_v` | 6.95739e-05 |
| `source` | ngspice |

### Startup

| Metric | Value |
| --- | --- |
| `overshoot_v` | 0 |
| `settled` | True |
| `source` | ngspice |
| `t_por_release_s` | 2e-05 |
| `t_settle_s` | 0.000310855 |
| `vref_final_v` | 1.22306 |
| `vref_target_v` | 1.22308 |

### Trim

| Metric | Value |
| --- | --- |
| `dnl_max_lsb` | 6.13376e-10 |
| `inl_max_lsb` | 9.40231e-10 |
| `is_monotonic` | True |
| `num_codes` | 128 |
| `source` | ngspice |
| `step_max_mv` | 0.963059 |
| `step_mean_mv` | 0.963059 |
| `step_min_mv` | 0.963059 |
| `trim_bits` | 7 |
| `trim_span_v` | 0.122308 |
| `vref_center_v` | 1.22308 |
| `vref_code0_v` | 1.16145 |
| `vref_code_max_v` | 1.28376 |

### Stability

| Metric | Value |
| --- | --- |
| `f_180_hz` | 1.18338e+07 |
| `gain_margin_db` | 20.7965 |
| `is_stable` | True |
| `loop_gain_dc_db` | 68 |
| `phase_margin_deg` | 56.6662 |
| `sign_convention` | return_ratio_neg_vret_over_vinj |
| `source` | ngspice |
| `ugf_hz` | 2.64991e+06 |

### Mismatch

| Metric | Value |
| --- | --- |
| `max_abs_err_trimmed_mv` | 0.461075 |
| `max_abs_err_untrimmed_mv` | 19.7666 |
| `mean_trimmed_v` | 1.22305 |
| `mean_untrimmed_v` | 1.22226 |
| `n_samples` | 32 |
| `passes_sigma_gate` | True |
| `passes_window_gate` | True |
| `seed` | 42 |
| `sigma_reduction_ratio` | 29.685 |
| `sigma_trimmed_mv` | 0.280491 |
| `sigma_untrimmed_mv` | 8.32638 |
| `source` | ngspice |
| `vref_target_v` | 1.22308 |
| `within_3mv_trimmed` | 32 |
| `within_3mv_untrimmed` | 9 |

## Data files

| File | Description |
| --- | --- |
| `bgr_metrics.json` | All scalar metrics |
| `*.csv` | Bench sweep waveforms |
| `logs/` | Simulator netlists, logs, and raw outputs |

