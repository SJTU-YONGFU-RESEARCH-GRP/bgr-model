# bgr-model — three-engine parity report

- **Tolerance:** <= 0.1% relative vs `python`
- **Engines:** python, ngspice, spectre
- **Strict mode:** on

| Metric | python | ngspice | spectre | Max Rel Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `temp.vref_at_t0_v` | 0.599996 | 0.599996 | 0.599996 | 0.0000% | PASS |
| `temp.tc_box_ppm_per_k` | 25.2666 | 25.2666 | 25.2666 | 0.0000% | PASS |
| `line.line_reg_v_per_v` | 0.00177828 | 0.00177828 | 0.00177828 | 0.0000% | PASS |
| `line.vref_at_vdd_nom_v` | 0.599996 | 0.599996 | 0.599996 | 0.0000% | PASS |
| `load.load_reg_v_per_a` | 20 | 20 | 20 | 0.0000% | PASS |
| `dropout.vdd_dropout_v` | 1.16057 | 1.16057 | 1.16057 | 0.0000% | PASS |
| `dropout.dropout_v` | 0.560578 | 0.560578 | 0.560578 | 0.0000% | PASS |
| `psrr.psrr_dc_db` | 55 | 55 | 55 | 0.0000% | PASS |
| `psrr.psrr_1khz_db` | 54.0313 | 54.0313 | 54.0313 | 0.0000% | PASS |
| `psrr.psrr_1mhz_db` | 21.0638 | 21.0638 | 21.0638 | 0.0000% | PASS |
| `noise.en_white_v_per_sqrt_hz` | 2.00001e-08 | 2.00001e-08 | 2.00001e-08 | 0.0000% | PASS |
| `noise.flicker_corner_hz` | 56.4359 | 56.436 | 56.4359 | 0.0000% | PASS |
| `noise.integrated_noise_v` | 6.32484e-05 | 6.32484e-05 | 6.32484e-05 | 0.0000% | PASS |
| `startup.vref_final_v` | 0.599956 | 0.599956 | 0.599956 | 0.0000% | PASS |
| `startup.t_settle_s` | 0.000345388 | 0.000345393 | 0.000345393 | 0.0014% | PASS |
| `trim.vref_center_v` | 0.599996 | 0.599996 | 0.599996 | 0.0000% | PASS |
| `trim.trim_span_v` | 0.0599996 | 0.0599996 | 0.0599996 | 0.0000% | PASS |
| `trim.step_mean_mv` | 0.472438 | 0.472438 | 0.472438 | 0.0000% | PASS |
| `stability.loop_gain_dc_db` | 66 | 66 | 66 | 0.0000% | PASS |
| `stability.ugf_hz` | 1.71901e+06 | 1.71901e+06 | 1.71901e+06 | 0.0000% | PASS |
| `stability.phase_margin_deg` | 53.6568 | 53.6568 | 53.6568 | 0.0000% | PASS |
| `stability.gain_margin_db` | 19.1169 | 19.1169 | 19.1169 | 0.0000% | PASS |
| `mismatch.sigma_untrimmed_mv` | 6.14969 | 6.14969 | 6.14969 | 0.0000% | PASS |
| `mismatch.sigma_trimmed_mv` | 0.136106 | 0.136106 | 0.136106 | 0.0000% | PASS |

Overall: **PASS**
