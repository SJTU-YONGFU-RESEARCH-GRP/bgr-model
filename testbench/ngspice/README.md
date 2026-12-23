# ngspice Testbenches (`bgr-model`)

Native behavioral SPICE decks for all 10 benches (7 core + 3 BGR-specific, zero Python replay).

| File | Analysis | Output vector |
| --- | --- | --- |
| `temp_sweep.cir` | `.dc temp -40 125` (uses `temper` in Tsividis $V_{BE}(T)$) | `temp_sweep.wrdata` |
| `line_reg.cir` | `.dc Vdd` around `VDD_NOM` | `line_reg.wrdata` |
| `load_reg.cir` | `.dc Iload` through noiseless `Rout` | `load_reg.wrdata` |
| `dropout_sweep.cir` | `.dc Vdd` through $C^\infty$ smooth dropout knee | `dropout_sweep.wrdata` |
| `psrr.cir` | `.ac dec` using linear RC + E-source biproper cascade | `psrr.wrdata` |
| `noise.cir` | `.noise` using thermal `Rwhite` + resistor model `rflk(kf, af=2, ef)` | `noise.wrdata` |
| `startup.cir` | `.tran` with POR PWL release + `Rstart`/`Cstart` ODE | `startup.wrdata` |
| `trim_sweep.cir` | `.dc Vcode 0 127 1` across 7-bit `R3out` digital trim | `trim_sweep.wrdata` |
| `stability.cir` | `.ac dec` inverting open-loop cascade (`Vret/Vinj = -T(s)`) | `stability.wrdata` |
| `mismatch.cir` | Parallel-bank `op` for BJT/op-amp/resistor Monte Carlo | `mismatch.txt` |

The Python runner (`src/bgr_model/ngspice_engine.py`) renders parameterized copies into `<output_dir>/logs/ngspice/`, executes `ngspice -b`, and parses the resulting outputs directly.
