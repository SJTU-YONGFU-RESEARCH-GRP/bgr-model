# Bandgap Reference Physical Macromodel (`bgr-model`)

Deep modeling reference for **`bgr-model`** (v0.2.0, P1 release).

## Related documentation

- [bench_spec.md](bench_spec.md) — 10 bench definitions (7 core + 3 BGR-specific), CLI flags, and `<= 0.1%` parity rules
- [golden_metrics.yaml](golden_metrics.yaml) — reference targets for Kuijk (1.25 V), Banba (0.6 V), and Brokaw (1.22 V) presets

## Unified macromodels (`configurable_bgr` & `configurable_bgr_loop`)

Implemented identically across **Python** (`src/bgr_model/physics.py` & `core.py`), **ngspice** (`src/bgr_model/ngspice_engine.py` & `testbench/ngspice/*.cir`), and **Cadence Spectre** (`veriloga/configurable_bgr.va` & `testbench/spectre/*.scs`):

| Module | Ports | Role |
| --- | --- | --- |
| `configurable_bgr` | `vref, vdd, vss, en, por` | 5-pin physical BGR macromodel (DC curvature, trim, dropout, PSRR, noise, POR startup) |
| `configurable_bgr_loop` | `vret, vinj, vss` | Open-loop negative-feedback return path (`Vret / Vinj = -T(s)`) for stability extraction |

| Port (`configurable_bgr`) | Direction | Role |
| --- | --- | --- |
| `vref` | output | Bandgap reference voltage output (through noiseless series `R_OUT_OHM`) |
| `vdd` | input | Positive supply rail |
| `vss` | input | Negative supply / ground reference |
| `en` | input | Active-high enable (`V(en, vss) > 0.5 V`) |
| `por` | input | Active-high power-on reset (active operation when `V(por, vss) < 0.5 V`) |

## Core physical equations

Let $k/q = 1.380649\times 10^{-23} / 1.602176634\times 10^{-19} \approx 8.617333\times 10^{-5}\ \text{V/K}$, $T = T_C + 273.15\ \text{K}$, and $T_0 = T_{0,C} + 273.15\ \text{K}$ (default $T_{0,C} = 27^\circ\text{C}$).

### 1. Tsividis $V_{BE}(T)$ physical curvature

Standard Tsividis base-emitter curvature physics:

$$
V_{BE}(T) = V_{G0} - (V_{G0} - V_{BE0})\frac{T}{T_0} - (\eta - \alpha)\frac{k}{q}\,T\ln\!\left(\frac{T}{T_0}\right)
$$

$$
\frac{dV_{BE}}{dT}(T) = -\frac{V_{G0} - V_{BE0}}{T_0} - (\eta - \alpha)\frac{k}{q}\left(\ln\!\frac{T}{T_0} + 1\right)
$$

### 2. Resistor linear TCs and topology PTAT multiplier $M_{\text{eff}}(T)$

$$
M_{\text{eff}}(T) = K_{\text{ptat}}\cdot\frac{R_2(T_0)}{R_1(T_0)}\cdot\frac{1 + \mathrm{TC}_2 \cdot 10^{-6}(T - T_0)}{1 + \mathrm{TC}_1 \cdot 10^{-6}(T - T_0)}
$$

where the topology PTAT multiplier `PTAT_GAIN_MULT` is:

- **$K_{\text{ptat}} = 1$** for **Kuijk** and **Banba** (single branch current through $R_2$)
- **$K_{\text{ptat}} = 2$** for **Brokaw** (both equal BJT emitter currents $I_1 + I_2 = 2I_1$ sum through the shared tail resistor $R_2$, halving the required physical ratio $R_2/R_1$)

When `r2_over_r1` is omitted (`None`), the physical ratio $R_2(T_0)/R_1(T_0)$ is solved analytically for zero local slope at $T_0$:

$$
\frac{R_2(T_0)}{R_1(T_0)} = \frac{-V'_{BE}(T_0)}{K_{\text{ptat}}\,\frac{k}{q}\ln(N)\left(1 + (\mathrm{TC}_2 - \mathrm{TC}_1)\cdot 10^{-6}\,T_0\right)}
$$

### 3. BJT area ratio $N$, op-amp offset $(1 + M_{\text{eff}})V_{OS}$, output scaling & 7-bit `R3out` trim

$$
\Delta V_{BE}(T) = \frac{k}{q}\,T\ln(N), \qquad
V_{\text{core}}(T) = V_{BE}(T) + M_{\text{eff}}(T)\,\Delta V_{BE}(T) + \big(1 + M_{\text{eff}}(T)\big)\,V_{OS}
$$

$$
K_{\text{out}}(T) = K_{\text{out},0}\cdot \frac{1 + \mathrm{TC}_3\cdot 10^{-6}(T - T_0)}{1 + \mathrm{TC}_2\cdot 10^{-6}(T - T_0)}
$$

$$
K_{\text{trim}}(c) = 1 + \left(c - 2^{B-1}\right)\cdot \frac{2\,\delta_{\text{span}}}{2^B - 1} + \gamma_{\text{bow}}\left(\frac{c - 2^{B-1}}{2^{B-1}}\right)^2, \qquad
V_{\text{bgr}}(T) = K_{\text{out}}(T)\,K_{\text{trim}}(c)\,V_{\text{core}}(T)
$$

#### Three topology presets

- **Kuijk preset (`kuijk`, ~1.25 V):** voltage-mode op-amp BGR, `PTAT_GAIN_MULT = 1`, `R2/R1 ≈ 11.13`, `out_scale = 1.0`, `vdd_nom_v = 3.3 V`, `N = 8`, `vg0 = 1.185 V`, `vbe0 = 0.65 V`, `eta = 3.5`, `alpha = 1.0`, `r1_tc = 20 ppm/K`, `r2_tc = 25 ppm/K`, `vos = 0.1 mV`.
- **Banba preset (`banba`, ~0.60 V):** generic 180 nm CMOS current-mode sub-bandgap (`PTAT_GAIN_MULT = 1`, `R2/R1 ≈ 10.76`, `out_scale = 0.47626`, `vdd_nom_v = 1.8 V`, `N = 8`, `vg0 = 1.15 V`, `vbe0 = 0.68 V`, `eta = 4.2`, `alpha = 0.0`, matched `r1_tc = r2_tc = r3_tc = -250 ppm/K`, `iq = 45 uA`).
- **Brokaw preset (`brokaw`, ~1.22 V):** classic 2-BJT Brokaw cell (`PTAT_GAIN_MULT = 2`, `R2/R1 ≈ 5.41`, `out_scale = 1.0`, `vdd_nom_v = 3.3 V`, `N = 8`, `vg0 = 1.165 V`, `vbe0 = 0.64 V`, `eta = 3.2`, `alpha = 1.0`, matched `25 ppm/K`, `iq = 40 uA`).

### 4. DC line regulation, smooth $C^\infty$ dropout, and output resistance

$$
V_{\text{dc}} = V_{\text{bgr}}(T) + k_{\text{line}}\,(V_{DD} - V_{DD,\text{nom}})
$$

Overflow-safe $C^\infty$ smooth dropout with smoothing scale $\sigma_{\text{do}} = V_{\text{dropout\_smooth}}$:

$$
V_{\text{ceil}} = \mathrm{smax}(V_{DD} - V_{\text{headroom}},\, 0;\, \sigma_{\text{do}}), \qquad
V_{\text{limited}} = \mathrm{smin}(V_{\text{dc}},\, V_{\text{ceil}};\, \sigma_{\text{do}})
$$

Under DC load $I_{\text{load}}$, $V_{\text{ref}} = V_{\text{int}} - R_{\text{out}}\,I_{\text{load}}$ via a noiseless series conductance $1/R_{\text{out}}$ between internal node `n_int` and pin `vref`.

### 5. Biproper AC-only PSRR (zero DC double-counting)

$$
F(s) = \begin{cases}
\left(\dfrac{1 + s/\omega_z}{1 + s/\omega_p}\right)^N, & f_z > 0,\ N \in \{1,2,3\} \\
\dfrac{1}{1 + s/\omega_p}, & f_z \le 0
\end{cases}, \qquad
H_{\text{total}}(s) = k_{\text{line}} + k_{\text{psrr}}\,\big(F(s) - 1\big)
$$

Because $F(0) = 1$, $V_{\text{line,ac}}(0) = 0$ identically (zero DC double-counting).

### 6. Output-referred noise (`n_noi`)

`BgrNoiseConfig.mode` supports two noise modeling modes (selected via `--noise-mode` on the CLI):

#### Behavioral mode (default, `mode = "behavioral"`)

Black-box output-referred noise density shaped by an optional 1st-order output pole $f_{lp}$:

$$
e_n(f) = \sqrt{\frac{e_{\text{white}}^2 + e_{\text{flicker}@1\text{Hz}}^2 / f^{E_F}}{1 + (f/f_{lp})^2}}, \qquad
V_{n,\text{rms}} = \sqrt{\int_{f_{\text{start}}}^{f_{\text{stop}}} e_n^2(f)\,df}
$$

#### Physical two-path device-level mode (`mode = "physical"`)

Decomposes output-referred PSD into a **loop-filtered path** (rolled off at the effective 1st-order loop bandwidth $f_{bw,\text{loop}}$, defaulting to $\mathrm{GBW} = f_{p1} \cdot 10^{A_{0,\text{dB}}/20}$ when `loop_bw_hz` is unset) and a **direct output path** (bypassing the loop pole), both optionally shaped by `en_lp_pole_hz`:

$$
S_{e_n,\text{out}}(f) = \frac{1}{1 + (f/f_{lp})^2}\left[
  \frac{S_{\text{loop},w} + S_{\text{loop},f1}/f^{E_F}}{1 + (f/f_{bw,\text{loop}})^2}
  + S_{\text{direct},w} + S_{\text{direct},f1}/f^{E_F}
\right]
$$

At operating temperature $T$, resistors and unit BJT noise scale from $T_0$ and branch current $I_{\text{PTAT}}(T)$:

- $R_1(T_0) = \Delta V_{BE}(T_0) / I_{\text{branch}}$ (if `r1_ohm` is unset), $R_2(T_0) = R_1(T_0)\cdot(R_2/R_1)$, and $R_3(T) = K_{\text{scale}}(T)\,R_2(T)$ where $K_{\text{scale}}(T) = K_{\text{out}}(T)\,K_{\text{trim}}$
- $r_e(T) = \dfrac{kT}{q\,I_{\text{PTAT}}(T)}$, unit BJT voltage-referred white PSD:
  $$
  S_{\text{BJT}}(T) = 2kT\,r_e(T) + 4kT\,R_B + 2q\,\frac{I_{\text{PTAT}}(T)}{\beta(T)}\,R_B^2
  $$
  (base-current shot term vanishes when $\beta_0 = 0$, i.e., $\beta \to \infty$)
- Noise gains $G_0 = K_{\text{scale}}\,M_{\text{eff}}(T)$ and $G_1 = K_{\text{scale}}\,(1 + M_{\text{eff}}(T))$

Shared integer topology code `NOISE_TOPO_MODE` selects the transfer gains identically across Python, ngspice, and Verilog-A:

| `NOISE_TOPO_MODE` | Topology / Flag | $G_{\text{op}}$ | Loop path ($S_{\text{loop}}$) | Direct path ($S_{\text{direct}}$) |
| --- | --- | --- | --- | --- |
| `0` | Voltage-mode (`kuijk`, `brokaw`, `has_output_bjt=False`) | $G_1$ | Op-amp ($G_1^2$), $R_1$ ($G_0^2 \cdot 4kTR_1$), $Q_1/Q_2$ ($(G_1^2+G_0^2)S_{\text{BJT}}$), mirror ($G_0^2$) | $R_2$ ($K_{\text{scale}}^2 \cdot 4kTR_2$) |
| `1` | Current-mode (`banba`, `malcovati`, `has_output_bjt=False`) | $G_1$ | Same as mode `0` | $R_2$ ($K_{\text{scale}}^2 \cdot 4kTR_2$) $+ R_{3,\text{out}}$ ($4kTR_3$) |
| `2` | 3-branch mirror-$Q_3$ (`has_output_bjt=True`) | $G_0$ | Op-amp ($G_0^2$), $R_1$ ($G_0^2 \cdot 4kTR_1$), $Q_1/Q_2$ ($2G_0^2 S_{\text{BJT}}$), mirror ($G_0^2$) | $R_2$ ($K_{\text{scale}}^2 \cdot 4kTR_2$) $+ Q_3$ ($K_{\text{scale}}^2 S_{\text{BJT}}$) |

For all three modes:

$$
S_{\text{loop},w} = G_{\text{op}}^2 e_{\text{op},w}^2 + G_0^2 \cdot 4kT R_1(T) + S_{Q1,Q2} + G_0^2 e_{\text{mir},w}^2, \qquad
S_{\text{loop},f1} = G_{\text{op}}^2 e_{\text{op},f1}^2 + G_0^2 e_{\text{mir},f1}^2
$$

with $S_{\text{direct},f1} = 0$ and midband white floor $e_{n,\text{midband},w} = \sqrt{S_{\text{loop},w} + S_{\text{direct},w}}$. In `bridge_vref.py`, physical mode maps $e_{n,\text{midband},w}$, $\sqrt{S_{\text{loop},f1} + S_{\text{direct},f1}}$, and `en_lp_pole_hz` (falling back to $f_{bw,\text{loop}}$ when unset) into the exported `VrefConfig.noise` block.

### 7. `analysis("tran")`-gated POR startup & zero-current deadlock escape

Active gate $u_{\text{en,por}} = \frac{1}{2}(1 + \tanh((V_{\text{en}} - 0.5)/0.02)) \cdot \frac{1}{2}(1 + \tanh((0.5 - V_{\text{por}})/0.02))$ drives internal state node `n_start`:

- In DC/AC/Noise (`!analysis("tran")`): $\alpha = u_{\text{en,por}}$ immediately.
- In Transient (`analysis("tran")`): $\tau_{\text{start}}\,\frac{d\alpha}{dt} + \alpha = u_{\text{en,por}}$.
- **Deadlock hold & escape**: holding `POR = VDD` keeps the circuit strictly in its zero-current reset state ($V_{\text{ref}} = V_{\text{init}}$, off-state leakage $0 < I_{Q,\text{off}} \le 100\ \text{pA}$). Releasing `POR` escapes the zero-current equilibrium monotonically to $V_{\text{bgr}}$, and mid-operation brownout re-POR cleanly resets and re-escapes without latch-up.

### 8. Feedback loop stability (`configurable_bgr_loop`, phase unwrap & negative sign)

Open-loop break-the-loop injection measures the inverting path $V_{\text{ret}}/V_{\text{inj}} = -T(s)$. Applying the textbook / Spectre `stb` negative-feedback return-ratio convention:

$$
T(s) = -\frac{V_{\text{ret}}(s)}{V_{\text{inj}}(s)} = A_0\,\frac{1 + s/\omega_{z1}}{(1 + s/\omega_{p1})(1 + s/\omega_{p2})(1 + s/\omega_{p3})}
$$

Phase $\angle T(j\omega)$ starts at $0^\circ$ at DC and is continuously unwrapped via `np.unwrap` across $-180^\circ$ toward $-270^\circ$:
$\mathrm{PM} = 180^\circ + \angle T(j\omega_{\text{UGF}})$ and $\mathrm{GM} = -20\log_{10}|T(j\omega_{180})|$.

### 9. Monte Carlo mismatch & 7-bit single-point trim

Each deterministic Gaussian draw (`seed = 42`, $N = 32$) perturbs BJT area ratio $N_k$, resistor ratio $(R_2/R_1)_k$, output divider $K_{\text{out},k}$, and op-amp offset $V_{OS,k}$. Each engine measures untrimmed $V_{\text{ref},k}$ at center code `64`, locks the nearest 7-bit integer code $c_k^*$ (accounting for smooth supply dropout compression), and re-simulates post-trim $\sigma$ against the qualification gates ($\sigma_{\text{trim}} \le 1.0\ \text{mV}$ and $32/32$ within $\pm 3.0\ \text{mV}$).

### 10. `bridge_vref.py` (`VrefConfig` TC1–TC6 polynomial export)

`src/bgr_model/bridge_vref.py` fits the zero-intercept 6th-order polynomial $\Delta V(\Delta T) = \sum_{k=1}^{6} c_k (T - T_0)^k$ to physical $V_{\text{bgr}}(T)$ (achieving `< 1 µV` max residual across `[-40, 125] °C`) and exports both a JSON payload and a live `datasheet-lab` `vref_model.config.VrefConfig` (`tc1_ppm_per_c`, `tc2_v_per_c2`, `tc_poly_v = (c3, c4, c5, c6)`) for system-level cosimulation.
