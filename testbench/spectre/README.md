# Cadence Spectre Testbenches (`bgr-model`)

Native Verilog-A testbenches instantiating `../../veriloga/configurable_bgr.va` (`configurable_bgr` 5-pin `vref vdd vss en por` and companion `configurable_bgr_loop`), zero Python replay.

| File | Analysis | PSFASCII output |
| --- | --- | --- |
| `temp_sweep.scs` | `dc param=temp` (`$temperature` in Kelvin) | `dc1.dc` (`temp`, `vref`) |
| `line_reg.scs` | `dc param=vdd_sweep` | `dc1.dc` (`vdd_sweep`, `vref`) |
| `load_reg.scs` | `dc param=iload_sweep` | `dc1.dc` (`iload_sweep`, `vref`) |
| `dropout_sweep.scs` | `dc param=vdd_sweep` through smooth dropout | `dc1.dc` (`vdd_sweep`, `vref`) |
| `psrr.scs` | `ac` with `mag=1.0` on `Vdd` (biproper `laplace_nd`) | `ac1.ac` (`freq`, `vref`) |
| `noise.scs` | `noise (vref 0)` with grounded `n_noi` | `noise1.noise` (`freq`, `out`) |
| `startup.scs` | `tran` with POR PWL release (`analysis("tran")`-gated ODE) | `tran1.tran.tran` (`time`, `vref`) |
| `trim_sweep.scs` | `dc param=trim_code_sweep start=0 stop=127 step=1` | `dc1.dc` (`trim_code_sweep`, `vref`) |
| `stability.scs` | `ac` on `configurable_bgr_loop` (`Vret/Vinj = -T(s)`) | `ac1.ac` (`freq`, `vret`) |
| `mismatch.scs` | Parallel-bank `dc` op across `configurable_bgr` Monte Carlo draws | `dc1.dc` (`vref_nom`, `vref_s*`) |

`src/bgr_model/spectre_engine.py` invokes `spectre +mt=1 -format psfascii` with a 60 s default timeout, parses the PSFASCII files directly, and automatically deletes `*ahdlSimDB*` after every run.
