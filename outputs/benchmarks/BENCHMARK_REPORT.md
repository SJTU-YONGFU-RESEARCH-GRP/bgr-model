# Silicon Literature Benchmark Report (JSSC 1974 / 1999 / 2001)

- **Overall Verdict:** **PASS**
- **Benchmarks Evaluated:** 3
- **Engines:** python, ngspice, spectre

## Summary Comparison (Published Silicon vs `bgr-model`)

| Paper | Topology | Published Vref | Sim Vref (T0) | Sim Temp Range | Published TC | Sim TC (Box) | Sim VDD_dropout | Curv Comp Active | Gates | 3-Engine Parity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `banba_jssc1999` | `banba` | 0.518 V | 0.518000 V | 0..100 °C | ~59.0 ppm/K (derived) | 27.39 ppm/K | 0.8206 V | `False` | PASS | PASS |
| `brokaw_jssc1974` | `brokaw` | 1.205 V | 1.204999 V | -55..125 °C | N/A (see note) | 16.14 ppm/K | 2.4240 V | `False` | PASS | PASS |
| `malcovati_jssc2001` | `banba` | 0.530 V | 0.530002 V | 0..80 °C | 7.5 ppm/°C (curv-comp) | 7.96 ppm/K | 0.8821 V | `True` | PASS | PASS |

## Banba et al. (JSSC 1999) — Sub-1-V CMOS BGR

- **Citation:** H. Banba, H. Shiga, A. Umezawa, T. Miyaba, T. Tanzawa, S. Atsumi, and K. Sakui, *"A CMOS Bandgap Reference Circuit with Sub-1-V Operation"*, IEEE Journal of Solid-State Circuits, Vol. 34, No. 5, pp. 670-674, May 1999 (DOI: `10.1109/4.760378`).
- **Process:** 0.4 um n-well CMOS (substrate PNP)
- **Topology / PTAT mult / R2/R1:** `banba` / `1.0` / `11.0469`
- **Curvature Compensation Available (`P1`):** `False`

### Acceptance Gates & Configuration Checks

| Gate | Kind | Actual | Limit | Pass | Note |
| --- | --- | --- | --- | --- | --- |
| `vref_at_t0_v` | `measurement` | `0.518` | 0.5180 +/- 0.0050 V | PASS |  |
| `tc_box_ppm_per_k` | `measurement` | `27.3896` | [15.0, 40.0] ppm/K | PASS | 1st-order Tsividis curvature |
| `vdd_dropout_v` | `measurement` | `0.820576` | <= 1.000 V | PASS |  |
| `psrr_dc_db` | `measurement` | `50` | >= 45.0 dB | PASS |  |
| `iq_a` | `config_check` | `2.2e-06` | <= 3.000e-06 A | PASS | Configured quiescent current check |

### Cross-Engine Parity

| Metric | python | ngspice | spectre | Max Rel Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `temp.vref_at_t0_v` | 0.518 | 0.518 | 0.518 | 0.0000% | PASS |
| `temp.tc_box_ppm_per_k` | 27.3896 | 27.3896 | 27.3896 | 0.0000% | PASS |
| `line.line_reg_v_per_v` | 0.00316228 | 0.00316228 | 0.00316228 | 0.0000% | PASS |
| `line.vref_at_vdd_nom_v` | 0.518 | 0.518 | 0.518 | 0.0000% | PASS |
| `dropout.vdd_dropout_v` | 0.820576 | 0.820576 | 0.820576 | 0.0000% | PASS |
| `dropout.dropout_v` | 0.302576 | 0.302576 | 0.302576 | 0.0000% | PASS |
| `psrr.psrr_dc_db` | 50 | 50 | 50 | 0.0000% | PASS |
| `psrr.psrr_1khz_db` | 46.9914 | 46.9914 | 46.9914 | 0.0000% | PASS |
| `psrr.psrr_1mhz_db` | 16.0314 | 16.0314 | 16.0314 | 0.0000% | PASS |
| `noise.en_white_v_per_sqrt_hz` | 6.00001e-08 | 6.00001e-08 | 6.00001e-08 | 0.0000% | PASS |
| `noise.integrated_noise_v` | 0.000189742 | 0.000189742 | 0.000189742 | 0.0000% | PASS |

## Brokaw (JSSC 1974) — Classic 2-BJT Brokaw Cell

- **Citation:** A. P. Brokaw, *"A Simple Three-Terminal IC Bandgap Reference"*, IEEE Journal of Solid-State Circuits, Vol. SC-9, No. 6, pp. 388-393, December 1974 (DOI: `10.1109/JSSC.1974.1050532`).
- **Process:** Standard junction-isolated bipolar IC (AD580)
- **Topology / PTAT mult / R2/R1:** `brokaw` / `2.0` / `5.3919`
- **Curvature Compensation Available (`P1`):** `False`

### Acceptance Gates & Configuration Checks

| Gate | Kind | Actual | Limit | Pass | Note |
| --- | --- | --- | --- | --- | --- |
| `vref_at_t0_v` | `measurement` | `1.205` | 1.2050 +/- 0.0050 V | PASS |  |
| `tc_box_ppm_per_k` | `measurement` | `16.1402` | [12.0, 25.0] ppm/K | PASS | 1st-order Tsividis curvature |
| `vdd_dropout_v` | `measurement` | `2.42396` | <= 3.000 V | PASS |  |
| `psrr_dc_db` | `measurement` | `65` | >= 60.0 dB | PASS |  |
| `ptat_gain_mult` | `config_check` | `2` | == 2.0 | PASS | Configured topology PTAT multiplier check |

### Cross-Engine Parity

| Metric | python | ngspice | spectre | Max Rel Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `temp.vref_at_t0_v` | 1.205 | 1.205 | 1.205 | 0.0000% | PASS |
| `temp.tc_box_ppm_per_k` | 16.1402 | 16.1402 | 16.1402 | 0.0000% | PASS |
| `line.line_reg_v_per_v` | 0.000562341 | 0.000562341 | 0.000562341 | 0.0000% | PASS |
| `line.vref_at_vdd_nom_v` | 1.205 | 1.205 | 1.205 | 0.0000% | PASS |
| `dropout.vdd_dropout_v` | 2.42396 | 2.42396 | 2.42396 | 0.0000% | PASS |
| `dropout.dropout_v` | 1.21896 | 1.21896 | 1.21896 | 0.0000% | PASS |
| `psrr.psrr_dc_db` | 65 | 65 | 65 | 0.0000% | PASS |
| `psrr.psrr_1khz_db` | 61.9901 | 61.9901 | 61.9901 | 0.0000% | PASS |
| `psrr.psrr_1mhz_db` | 25.0432 | 25.0432 | 25.0432 | 0.0000% | PASS |
| `noise.en_white_v_per_sqrt_hz` | 3.00001e-08 | 3.00001e-08 | 3.00001e-08 | 0.0000% | PASS |
| `noise.integrated_noise_v` | 9.48718e-05 | 9.48717e-05 | 9.48718e-05 | 0.0000% | PASS |

## Malcovati et al. (JSSC 2001) — Curvature-Compensated 1-V BiCMOS BGR

- **Citation:** P. Malcovati, F. Maloberti, C. Fiocchi, and M. Pruzzi, *"Curvature-Compensated BiCMOS Bandgap with 1-V Supply Voltage"*, IEEE Journal of Solid-State Circuits, Vol. 36, No. 7, pp. 1076-1081, July 2001 (DOI: `10.1109/4.933463`).
- **Process:** 0.8 um BiCMOS
- **Topology / PTAT mult / R2/R1:** `banba` / `1.0` / `10.8090`
- **Curvature Compensation Available (`P1`):** `True`
- **Applied P1 Fields:** `beta_0, curv_comp_gain, r1_tc2_ppm_per_k2, r2_tc2_ppm_per_k2, r3_tc2_ppm_per_k2`

### Acceptance Gates & Configuration Checks

| Gate | Kind | Actual | Limit | Pass | Note |
| --- | --- | --- | --- | --- | --- |
| `vref_at_t0_v` | `measurement` | `0.530002` | 0.5300 +/- 0.0050 V | PASS |  |
| `tc_box_ppm_per_k` | `measurement` | `7.96052` | [1.0, 10.5] ppm/K | PASS | P1 curvature compensation active |
| `vdd_dropout_v` | `measurement` | `0.882075` | <= 0.960 V | PASS |  |
| `psrr_dc_db` | `measurement` | `41.6435` | >= 40.0 dB | PASS |  |

### Cross-Engine Parity

| Metric | python | ngspice | spectre | Max Rel Err | Pass |
| --- | --- | --- | --- | --- | --- |
| `temp.vref_at_t0_v` | 0.530002 | 0.530002 | 0.530002 | 0.0000% | PASS |
| `temp.tc_box_ppm_per_k` | 7.96052 | 7.96052 | 7.96052 | 0.0000% | PASS |
| `line.line_reg_v_per_v` | 0.00849051 | 0.00849051 | 0.00849051 | 0.0000% | PASS |
| `line.vref_at_vdd_nom_v` | 0.530002 | 0.530002 | 0.530002 | 0.0000% | PASS |
| `dropout.vdd_dropout_v` | 0.882075 | 0.882075 | 0.882075 | 0.0000% | PASS |
| `dropout.dropout_v` | 0.352073 | 0.352073 | 0.352073 | 0.0000% | PASS |
| `psrr.psrr_dc_db` | 41.6435 | 41.6435 | 41.6435 | 0.0000% | PASS |
| `psrr.psrr_1khz_db` | 40.7429 | 40.7429 | 40.7429 | 0.0000% | PASS |
| `psrr.psrr_1mhz_db` | 9.98023 | 9.98023 | 9.98023 | 0.0000% | PASS |
| `noise.en_white_v_per_sqrt_hz` | 3.50001e-08 | 3.50001e-08 | 3.50001e-08 | 0.0000% | PASS |
| `noise.integrated_noise_v` | 0.000110684 | 0.000110684 | 0.000110684 | 0.0000% | PASS |

## Generated `/dev-plot` SVG Artifacts

- `banba_jssc1999_temp_sweep.svg`
- `banba_jssc1999_line_reg.svg`
- `banba_jssc1999_dropout.svg`
- `banba_jssc1999_psrr.svg`
- `banba_jssc1999_noise.svg`
- `brokaw_jssc1974_temp_sweep.svg`
- `brokaw_jssc1974_line_reg.svg`
- `brokaw_jssc1974_dropout.svg`
- `brokaw_jssc1974_psrr.svg`
- `brokaw_jssc1974_noise.svg`
- `malcovati_jssc2001_temp_sweep.svg`
- `malcovati_jssc2001_line_reg.svg`
- `malcovati_jssc2001_dropout.svg`
- `malcovati_jssc2001_psrr.svg`
- `malcovati_jssc2001_noise.svg`
- `papers_temp_drift_ppm.svg`
