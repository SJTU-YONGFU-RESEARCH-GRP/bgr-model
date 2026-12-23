# bgr-model — three-engine parity report

- **Tolerance:** <= 0.1% relative vs `python`
- **Engines:** python, ngspice, spectre
- **Strict mode:** on

| Metric | python | ngspice | spectre | Max Rel Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `temp.vref_at_t0_v` | 1.22308 | 1.22308 | 1.22308 | 0.0000% | PASS |
| `temp.tc_box_ppm_per_k` | 13.6248 | 13.6248 | 13.6248 | 0.0000% | PASS |
| `line.line_reg_v_per_v` | 0.000794328 | 0.000794328 | 0.000794328 | 0.0000% | PASS |
| `line.vref_at_vdd_nom_v` | 1.22308 | 1.22308 | 1.22308 | 0.0000% | PASS |
| `load.load_reg_v_per_a` | 8 | 8 | 8 | 0.0000% | PASS |
| `dropout.vdd_dropout_v` | 1.63401 | 1.63401 | 1.63401 | 0.0000% | PASS |
| `dropout.dropout_v` | 0.410923 | 0.410923 | 0.410923 | 0.0000% | PASS |
| `psrr.psrr_dc_db` | 62 | 62 | 62 | 0.0000% | PASS |
| `psrr.psrr_1khz_db` | 60.4033 | 60.4033 | 60.4033 | 0.0000% | PASS |
| `psrr.psrr_1mhz_db` | 24.0003 | 24.0003 | 24.0003 | 0.0000% | PASS |
| `noise.en_white_v_per_sqrt_hz` | 2.20001e-08 | 2.20001e-08 | 2.20001e-08 | 0.0000% | PASS |
| `noise.flicker_corner_hz` | 67.1156 | 67.1156 | 67.1156 | 0.0000% | PASS |
| `noise.integrated_noise_v` | 6.95739e-05 | 6.95739e-05 | 6.95739e-05 | 0.0000% | PASS |
| `startup.vref_final_v` | 1.22306 | 1.22306 | 1.22306 | 0.0000% | PASS |
| `startup.t_settle_s` | 0.00031085 | 0.000310855 | 0.000310854 | 0.0016% | PASS |
| `trim.vref_center_v` | 1.22308 | 1.22308 | 1.22308 | 0.0000% | PASS |
| `trim.trim_span_v` | 0.122308 | 0.122308 | 0.122308 | 0.0000% | PASS |
| `trim.step_mean_mv` | 0.963059 | 0.963059 | 0.963059 | 0.0000% | PASS |
| `stability.loop_gain_dc_db` | 68 | 68 | 68 | 0.0000% | PASS |
| `stability.ugf_hz` | 2.64991e+06 | 2.64991e+06 | 2.64991e+06 | 0.0000% | PASS |
| `stability.phase_margin_deg` | 56.6662 | 56.6662 | 56.6662 | 0.0000% | PASS |
| `stability.gain_margin_db` | 20.7965 | 20.7965 | 20.7965 | 0.0000% | PASS |
| `mismatch.sigma_untrimmed_mv` | 8.32638 | 8.32638 | 8.32638 | 0.0000% | PASS |
| `mismatch.sigma_trimmed_mv` | 0.280491 | 0.280491 | 0.280491 | 0.0000% | PASS |

Overall: **PASS**
