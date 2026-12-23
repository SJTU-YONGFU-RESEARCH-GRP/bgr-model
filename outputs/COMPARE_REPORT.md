# bgr-model — three-engine parity report

- **Tolerance:** <= 0.1% relative vs `python`
- **Engines:** python, ngspice, spectre
- **Strict mode:** on

| Metric | python | ngspice | spectre | Max Rel Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `temp.vref_at_t0_v` | 1.24997 | 1.24997 | 1.24997 | 0.0000% | PASS |
| `temp.tc_box_ppm_per_k` | 14.6894 | 14.6894 | 14.6894 | 0.0000% | PASS |
| `line.line_reg_v_per_v` | 0.001 | 0.001 | 0.001 | 0.0000% | PASS |
| `line.vref_at_vdd_nom_v` | 1.24998 | 1.24998 | 1.24998 | 0.0000% | PASS |
| `load.load_reg_v_per_a` | 10 | 10 | 10 | 0.0000% | PASS |
| `dropout.vdd_dropout_v` | 1.61165 | 1.61165 | 1.61165 | 0.0000% | PASS |
| `dropout.dropout_v` | 0.361678 | 0.361678 | 0.361678 | 0.0000% | PASS |
| `psrr.psrr_dc_db` | 60 | 60 | 60 | 0.0000% | PASS |
| `psrr.psrr_1khz_db` | 56.9901 | 56.9901 | 56.9901 | 0.0000% | PASS |
| `psrr.psrr_1mhz_db` | 20.0432 | 20.0432 | 20.0432 | 0.0000% | PASS |
| `noise.en_white_v_per_sqrt_hz` | 2.50001e-08 | 2.50001e-08 | 2.50001e-08 | 0.0000% | PASS |
| `noise.flicker_corner_hz` | 64.0509 | 64.0509 | 64.0509 | 0.0000% | PASS |
| `noise.integrated_noise_v` | 7.90611e-05 | 7.9061e-05 | 7.90611e-05 | 0.0000% | PASS |
| `startup.vref_final_v` | 1.24989 | 1.24989 | 1.24989 | 0.0000% | PASS |
| `startup.t_settle_s` | 0.000345388 | 0.000345394 | 0.000345393 | 0.0016% | PASS |
| `trim.vref_center_v` | 1.24998 | 1.24998 | 1.24998 | 0.0000% | PASS |
| `trim.trim_span_v` | 0.124998 | 0.124998 | 0.124998 | 0.0000% | PASS |
| `trim.step_mean_mv` | 0.984233 | 0.984233 | 0.984233 | 0.0000% | PASS |
| `stability.loop_gain_dc_db` | 70 | 70 | 70 | 0.0000% | PASS |
| `stability.ugf_hz` | 2.69547e+06 | 2.69547e+06 | 2.69547e+06 | 0.0000% | PASS |
| `stability.phase_margin_deg` | 52.9179 | 52.9179 | 52.9179 | 0.0000% | PASS |
| `stability.gain_margin_db` | 19.4062 | 19.4062 | 19.4062 | 0.0000% | PASS |
| `mismatch.sigma_untrimmed_mv` | 8.54873 | 8.54873 | 8.54873 | 0.0000% | PASS |
| `mismatch.sigma_trimmed_mv` | 0.282289 | 0.282289 | 0.282289 | 0.0000% | PASS |

Overall: **PASS**
