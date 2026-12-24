"""Configuration dataclasses and topology presets for physics-based BGR macromodels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

BOLTZMANN_K = 1.380649e-23
ELECTRON_Q = 1.602176634e-19
K_OVER_Q = BOLTZMANN_K / ELECTRON_Q


class BgrTopology(str, Enum):
    """Supported on-chip bandgap reference topologies."""

    KUIJK = "kuijk"
    BANBA = "banba"
    BROKAW = "brokaw"
    MALCOVATI = "malcovati"


class NoiseModelMode(str, Enum):
    """Output noise modeling mode (black-box behavioral vs device-level physical)."""

    BEHAVIORAL = "behavioral"
    PHYSICAL = "physical"


@dataclass(frozen=True)
class BenchSweepConfig:
    """Default sweep ranges for core and BGR-specific characterization benches."""

    temp_start_c: float = -40.0
    temp_stop_c: float = 125.0
    temp_points: int = 51
    vdd_scale_start: float = 0.9
    vdd_scale_stop: float = 1.1
    vdd_points: int = 51
    vdd_dropout_start_v: float = 0.4
    vdd_dropout_stop_scale: float = 1.05
    vdd_dropout_points: int = 401
    dropout_threshold_v: float = 0.01
    i_load_max_a: float = 1.0e-3
    i_load_points: int = 51
    f_start_hz: float = 1.0
    f_stop_hz: float = 10.0e6
    points_per_decade: int = 10
    startup_duration_s: float = 500.0e-6
    startup_points: int = 1001
    por_release_s: float = 20.0e-6
    por_fall_s: float = 10.0e-9
    settle_epsilon_frac: float = 0.001

    # P1 BGR-specific bench sweep defaults
    stability_f_start_hz: float = 1.0
    stability_f_stop_hz: float = 100.0e6
    stability_points_per_decade: int = 20
    mismatch_samples: int = 32
    mismatch_seed: int = 42

    def __post_init__(self) -> None:
        if not (math.isfinite(self.temp_start_c) and math.isfinite(self.temp_stop_c)):
            raise ValueError("temperature sweep bounds must be finite")
        if self.temp_stop_c <= self.temp_start_c:
            raise ValueError("temp_stop_c must be strictly greater than temp_start_c")
        if self.temp_points < 2:
            raise ValueError("temp_points must be >= 2")
        if self.vdd_scale_stop <= self.vdd_scale_start or self.vdd_scale_start <= 0.0:
            raise ValueError("requires 0 < vdd_scale_start < vdd_scale_stop")
        if self.vdd_points < 2 or self.vdd_dropout_points < 2:
            raise ValueError("vdd_points and vdd_dropout_points must be >= 2")
        if self.i_load_max_a <= 0.0 or self.i_load_points < 2:
            raise ValueError("requires i_load_max_a > 0 and i_load_points >= 2")
        if self.f_start_hz <= 0.0 or self.f_stop_hz <= self.f_start_hz:
            raise ValueError("requires 0 < f_start_hz < f_stop_hz")
        if (
            self.stability_f_start_hz <= 0.0
            or self.stability_f_stop_hz <= self.stability_f_start_hz
        ):
            raise ValueError("requires 0 < stability_f_start_hz < stability_f_stop_hz")

    @property
    def num_decades(self) -> float:
        """Return number of frequency decades in AC/noise sweeps."""
        if self.f_start_hz <= 0.0 or self.f_stop_hz <= 0.0:
            return 0.0
        return math.log10(self.f_stop_hz / self.f_start_hz)


@dataclass(frozen=True)
class BgrNoiseConfig:
    """Output-referred noise spectrum parameters (behavioral or two-path physical)."""

    en_white_v_per_sqrt_hz: float = 25.0e-9
    en_flicker_1hz_v_per_sqrt_hz: float = 200.0e-9
    en_flicker_ef: float = 1.0
    en_lp_pole_hz: float = 0.0
    enable_noise: bool = True

    # Physical device-level noise mode (active when mode == NoiseModelMode.PHYSICAL)
    mode: NoiseModelMode = NoiseModelMode.BEHAVIORAL
    opamp_en_white_v_per_sqrt_hz: float = 12.0e-9
    opamp_en_flicker_1hz_v_per_sqrt_hz: float = 100.0e-9
    r1_ohm: float | None = None
    bjt_rb_ohm: float = 100.0
    mirror_en_white_v_per_sqrt_hz: float = 0.0
    mirror_en_flicker_1hz_v_per_sqrt_hz: float = 0.0
    loop_bw_hz: float | None = None
    has_output_bjt: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.mode, str) and not isinstance(self.mode, NoiseModelMode):
            object.__setattr__(self, "mode", NoiseModelMode(self.mode.strip().lower()))
        for name, val in (
            ("en_white_v_per_sqrt_hz", self.en_white_v_per_sqrt_hz),
            ("en_flicker_1hz_v_per_sqrt_hz", self.en_flicker_1hz_v_per_sqrt_hz),
            ("en_lp_pole_hz", self.en_lp_pole_hz),
            ("opamp_en_white_v_per_sqrt_hz", self.opamp_en_white_v_per_sqrt_hz),
            ("opamp_en_flicker_1hz_v_per_sqrt_hz", self.opamp_en_flicker_1hz_v_per_sqrt_hz),
            ("bjt_rb_ohm", self.bjt_rb_ohm),
            ("mirror_en_white_v_per_sqrt_hz", self.mirror_en_white_v_per_sqrt_hz),
            ("mirror_en_flicker_1hz_v_per_sqrt_hz", self.mirror_en_flicker_1hz_v_per_sqrt_hz),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not math.isfinite(self.en_flicker_ef) or self.en_flicker_ef <= 0.0:
            raise ValueError("en_flicker_ef must be finite and positive")
        if self.r1_ohm is not None and (not math.isfinite(self.r1_ohm) or self.r1_ohm <= 0.0):
            raise ValueError("r1_ohm must be finite and positive when specified")
        if self.loop_bw_hz is not None and (
            not math.isfinite(self.loop_bw_hz) or self.loop_bw_hz <= 0.0
        ):
            raise ValueError("loop_bw_hz must be finite and positive when specified")

    @property
    def is_physical(self) -> bool:
        """Return True when device-level two-path physical noise modeling is active."""
        return self.mode == NoiseModelMode.PHYSICAL

    @property
    def enabled(self) -> bool:
        """Return True when any noise mechanism is active."""
        if not self.enable_noise:
            return False
        if self.is_physical:
            return True
        return self.en_white_v_per_sqrt_hz > 0.0 or self.en_flicker_1hz_v_per_sqrt_hz > 0.0


def _solve_zero_tc_ratio(
    *,
    t0_k: float,
    vg0_v: float,
    vbe0_v: float,
    eta: float,
    alpha: float,
    n_area_ratio: float,
    r1_tc_ppm_per_k: float,
    r2_tc_ppm_per_k: float,
    r3_tc_ppm_per_k: float,
    vos_v: float,
    ptat_gain_mult: float,
    beta_0: float = 0.0,
    beta_xtb: float = 1.5,
    i_branch_a: float = 0.0,
    r_base_err_ohm: float = 0.0,
) -> float:
    """Solve :math:`R_2(T_0)/R_1(T_0)` for exact zero TC of :math:`V_{bgr}(T)` at :math:`T_0`.

    Includes Tsividis :math:`dV_{BE}/dT`, resistor ratio TCs (:math:`R_1, R_2, R_3`),
    systematic op-amp offset :math:`(1 + M_{\\text{eff}}(T)) V_{OS}`, and optional finite
    parasitic BJT :math:`\\beta(T)` / base-current voltage error derivatives.
    """
    dvbe_dt0 = -(vg0_v - vbe0_v) / t0_k - (eta - alpha) * K_OVER_Q
    alpha_32 = (r3_tc_ppm_per_k - r2_tc_ppm_per_k) * 1.0e-6
    alpha_31 = (r3_tc_ppm_per_k - r1_tc_ppm_per_k) * 1.0e-6
    lam = K_OVER_Q * math.log(n_area_ratio)

    if beta_0 > 0.0:
        alpha_f0 = beta_0 / (beta_0 + 1.0)
        gamma_beta = beta_xtb / (t0_k * (beta_0 + 1.0))
        v_ib0 = (i_branch_a / beta_0) * r_base_err_ohm
        dv_ib_dt0 = -v_ib0 * (beta_xtb / t0_k)
    else:
        alpha_f0 = 1.0
        gamma_beta = 0.0
        v_ib0 = 0.0
        dv_ib_dt0 = 0.0

    alpha_eff = alpha_31 + gamma_beta
    numer = -(dvbe_dt0 + dv_ib_dt0 + alpha_32 * (vbe0_v + vos_v + v_ib0))
    denom = lam * (1.0 + alpha_eff * t0_k) + alpha_eff * vos_v
    if not (math.isfinite(numer) and math.isfinite(denom)) or denom <= 0.0 or numer <= 0.0:
        raise ValueError("positive zero-TC resistor ratio does not exist")
    return (numer / denom) / (ptat_gain_mult * alpha_f0)


@dataclass(frozen=True)
class BgrConfig:
    """Unified physics-based Bandgap Reference macromodel configuration.

    Core physics follow the Tsividis :math:`V_{BE}(T)` curvature equation,
    linear resistor TCs, BJT emitter area ratio :math:`N`, op-amp systematic
    offset amplification :math:`(1 + M_{\\text{eff}})V_{OS}`, output resistor scaling
    (:math:`K_{out} = R_{3,out}/R_2`), topology PTAT multiplier
    (``1`` for Kuijk/Banba, ``2`` for Brokaw tail-resistor current summation),
    and 7-bit passive ``R3out`` trim.
    """

    topology: BgrTopology = BgrTopology.KUIJK
    t0_c: float = 27.0
    vg0_v: float = 1.185
    vbe0_v: float = 0.65
    eta: float = 3.5
    alpha: float = 1.0
    n_area_ratio: float = 8.0
    r2_over_r1: float | None = None
    r1_tc_ppm_per_k: float = 20.0
    r2_tc_ppm_per_k: float = 25.0
    r3_tc_ppm_per_k: float = 25.0
    r1_tc2_ppm_per_k2: float = 0.0
    r2_tc2_ppm_per_k2: float = 0.0
    r3_tc2_ppm_per_k2: float = 0.0
    curv_comp_gain: float = 0.0
    beta_0: float = 0.0
    beta_xtb: float = 1.5
    r_base_err_ohm: float = 0.0
    vos_v: float = 1.0e-4
    out_scale: float = 1.0
    i_branch_a: float = 3.0e-6
    ibias_ptat_frac: float = 1.0

    # 7-bit R3out trim
    trim_bits: int = 7
    trim_code: int = 64
    trim_span_fraction: float = 0.05
    trim_bow_frac: float = 0.0

    # Supply & smooth dropout
    vdd_nom_v: float = 3.3
    vss_v: float = 0.0
    v_headroom_v: float = 0.35
    v_dropout_smooth_v: float = 0.02

    # Line regulation & biproper AC-only PSRR
    line_reg_v_per_v: float | None = None
    psrr_dc_db: float = 60.0
    line_pole_hz: float = 1.0e5
    psrr_zero_hz: float = 1.0e3
    psrr_order: int = 1

    # Output resistance & quiescent current
    r_out_ohm: float = 10.0
    load_pole_hz: float = 1.0e6
    iq_a: float = 30.0e-6
    iq_tc_a_per_c: float = 0.0
    iq_off_a: float = 50.0e-12

    # Startup dynamics (POR release -> exponential settling)
    tau_start_s: float = 50.0e-6
    v_init_v: float = 0.0

    # Internal feedback loop stability model (return ratio T(s))
    loop_gain_dc_db: float = 70.0
    loop_p1_hz: float = 1.0e3
    loop_p2_hz: float = 4.5e6
    loop_p3_hz: float = 25.0e6
    loop_z1_hz: float = 0.0

    # Monte Carlo mismatch 1-sigma parameters (BJT area, op-amp Vos, resistors)
    sigma_n_area_frac: float = 0.015
    sigma_vos_v: float = 0.8e-3
    sigma_r_ratio_frac: float = 0.005
    sigma_r3_scale_frac: float = 0.002

    # Sweep & noise sub-configs
    sweep: BenchSweepConfig = BenchSweepConfig()
    noise: BgrNoiseConfig = BgrNoiseConfig()

    def __post_init__(self) -> None:
        t0_k = self.t0_c + 273.15
        if not math.isfinite(t0_k) or t0_k <= 0.0:
            raise ValueError("t0_c must be above absolute zero")
        if self.vg0_v <= self.vbe0_v or self.vbe0_v <= 0.0:
            raise ValueError("requires vg0_v > vbe0_v > 0")
        if self.eta <= self.alpha:
            raise ValueError("requires eta > alpha for physical Tsividis curvature")
        if not math.isfinite(self.n_area_ratio) or self.n_area_ratio <= 1.0:
            raise ValueError("n_area_ratio must be finite and > 1")
        if self.out_scale <= 0.0:
            raise ValueError("out_scale must be positive")
        if self.vdd_nom_v <= self.vss_v:
            raise ValueError("vdd_nom_v must exceed vss_v")
        if self.trim_bits < 1:
            raise ValueError("trim_bits must be >= 1")
        max_code = (1 << self.trim_bits) - 1
        if not 0 <= self.trim_code <= max_code:
            raise ValueError(f"trim_code must be in [0, {max_code}]")
        if not 0.0 <= self.trim_span_fraction < 1.0:
            raise ValueError("trim_span_fraction must be in [0, 1)")
        if not math.isfinite(self.trim_bow_frac) or abs(self.trim_bow_frac) >= 0.5:
            raise ValueError("trim_bow_frac must be finite and have magnitude < 0.5")
        if self.r_out_ohm <= 0.0:
            raise ValueError("r_out_ohm must be positive")
        if self.tau_start_s <= 0.0:
            raise ValueError("tau_start_s must be positive")
        if self.v_dropout_smooth_v <= 0.0:
            raise ValueError("v_dropout_smooth_v must be positive")
        if not 1 <= int(self.psrr_order) <= 3:
            raise ValueError("psrr_order must be 1, 2, or 3")
        if self.loop_gain_dc_db <= 0.0 or self.loop_p1_hz <= 0.0 or self.loop_p2_hz <= 0.0:
            raise ValueError("loop_gain_dc_db, loop_p1_hz, and loop_p2_hz must be positive")
        if self.loop_p3_hz < 0.0 or self.loop_z1_hz < 0.0:
            raise ValueError("loop_p3_hz and loop_z1_hz must be non-negative")
        for sig_name, sig_val in (
            ("sigma_n_area_frac", self.sigma_n_area_frac),
            ("sigma_vos_v", self.sigma_vos_v),
            ("sigma_r_ratio_frac", self.sigma_r_ratio_frac),
            ("sigma_r3_scale_frac", self.sigma_r3_scale_frac),
        ):
            if not math.isfinite(sig_val) or sig_val < 0.0:
                raise ValueError(f"{sig_name} must be finite and non-negative")
        for param_name, param_val in (
            ("r1_tc2_ppm_per_k2", self.r1_tc2_ppm_per_k2),
            ("r2_tc2_ppm_per_k2", self.r2_tc2_ppm_per_k2),
            ("r3_tc2_ppm_per_k2", self.r3_tc2_ppm_per_k2),
            ("curv_comp_gain", self.curv_comp_gain),
            ("beta_xtb", self.beta_xtb),
        ):
            if not math.isfinite(param_val):
                raise ValueError(f"{param_name} must be finite")
        if not math.isfinite(self.beta_0) or self.beta_0 < 0.0:
            raise ValueError("beta_0 must be finite and non-negative (0 disables finite-beta)")
        if not math.isfinite(self.r_base_err_ohm) or self.r_base_err_ohm < 0.0:
            raise ValueError("r_base_err_ohm must be finite and non-negative")
        if not math.isfinite(self.i_branch_a) or self.i_branch_a < 0.0:
            raise ValueError("i_branch_a must be finite and non-negative")
        if self.noise.is_physical and self.i_branch_a <= 0.0:
            raise ValueError("physical noise mode requires i_branch_a > 0")
        if not math.isfinite(self.ibias_ptat_frac) or not 0.0 <= self.ibias_ptat_frac <= 1.0:
            raise ValueError("ibias_ptat_frac must be in [0, 1]")
        for tc1, tc2 in (
            (self.r1_tc_ppm_per_k, self.r1_tc2_ppm_per_k2),
            (self.r2_tc_ppm_per_k, self.r2_tc2_ppm_per_k2),
            (self.r3_tc_ppm_per_k, self.r3_tc2_ppm_per_k2),
        ):
            dt_lo = self.sweep.temp_start_c - self.t0_c
            dt_hi = self.sweep.temp_stop_c - self.t0_c
            check_dts = [dt_lo, 0.0, dt_hi]
            if tc2 > 0.0:
                dt_vertex = -tc1 / (2.0 * tc2)
                if min(dt_lo, dt_hi) <= dt_vertex <= max(dt_lo, dt_hi):
                    check_dts.append(dt_vertex)
            for dt in check_dts:
                if 1.0 + tc1 * 1.0e-6 * dt + tc2 * 1.0e-6 * dt * dt <= 0.0:
                    raise ValueError("resistor factor crosses zero in temperature sweep range")
        if self.vdd_nom_v * self.sweep.vdd_dropout_stop_scale <= self.sweep.vdd_dropout_start_v:
            raise ValueError("dropout sweep stop voltage must exceed vdd_dropout_start_v")
        if self.r2_over_r1 is not None:
            if not math.isfinite(self.r2_over_r1) or self.r2_over_r1 <= 0.0:
                raise ValueError("r2_over_r1 must be finite and positive")
        else:
            _solve_zero_tc_ratio(
                t0_k=t0_k,
                vg0_v=self.vg0_v,
                vbe0_v=self.vbe0_v,
                eta=self.eta,
                alpha=self.alpha,
                n_area_ratio=self.n_area_ratio,
                r1_tc_ppm_per_k=self.r1_tc_ppm_per_k,
                r2_tc_ppm_per_k=self.r2_tc_ppm_per_k,
                r3_tc_ppm_per_k=self.r3_tc_ppm_per_k,
                vos_v=self.vos_v,
                ptat_gain_mult=self.ptat_gain_mult,
                beta_0=self.beta_0,
                beta_xtb=self.beta_xtb,
                i_branch_a=self.i_branch_a,
                r_base_err_ohm=self.r_base_err_ohm,
            )

    @property
    def t0_k(self) -> float:
        """Reference temperature in Kelvin."""
        return self.t0_c + 273.15

    @property
    def ptat_gain_mult(self) -> float:
        """Topology PTAT summation factor (``2.0`` for Brokaw, ``1.0`` for Kuijk/Banba)."""
        return 2.0 if self.topology == BgrTopology.BROKAW else 1.0

    @property
    def effective_r2_over_r1(self) -> float:
        """Resolved nominal physical resistor ratio :math:`R_2(T_0)/R_1(T_0)`."""
        if self.vdd_nom_v * self.sweep.vdd_dropout_stop_scale <= self.sweep.vdd_dropout_start_v:
            raise ValueError("dropout sweep stop voltage must exceed vdd_dropout_start_v")
        if self.r2_over_r1 is not None:
            return float(self.r2_over_r1)
        return _solve_zero_tc_ratio(
            t0_k=self.t0_k,
            vg0_v=self.vg0_v,
            vbe0_v=self.vbe0_v,
            eta=self.eta,
            alpha=self.alpha,
            n_area_ratio=self.n_area_ratio,
            r1_tc_ppm_per_k=self.r1_tc_ppm_per_k,
            r2_tc_ppm_per_k=self.r2_tc_ppm_per_k,
            r3_tc_ppm_per_k=self.r3_tc_ppm_per_k,
            vos_v=self.vos_v,
            ptat_gain_mult=self.ptat_gain_mult,
            beta_0=self.beta_0,
            beta_xtb=self.beta_xtb,
            i_branch_a=self.i_branch_a,
            r_base_err_ohm=self.r_base_err_ohm,
        )

    @property
    def effective_ptat_gain(self) -> float:
        """Resolved total PTAT multiplier at :math:`T_0` including finite :math:`\\beta_0`."""
        alpha_f0 = (self.beta_0 / (self.beta_0 + 1.0)) if self.beta_0 > 0.0 else 1.0
        return self.ptat_gain_mult * self.effective_r2_over_r1 * alpha_f0

    @property
    def trim_center_code(self) -> int:
        """Center trim code corresponding to unity gain (64 for 7-bit)."""
        return 1 << (self.trim_bits - 1)

    @property
    def trim_lsb_frac(self) -> float:
        """Fractional output step per LSB across the full ``trim_bits`` span."""
        if self.trim_span_fraction == 0.0:
            return 0.0
        return (2.0 * self.trim_span_fraction) / float((1 << self.trim_bits) - 1)

    @property
    def trim_factor(self) -> float:
        """Multiplicative trim scaling factor at ``trim_code``."""
        mid = float(self.trim_center_code)
        u = (self.trim_code - mid) / max(mid, 1.0)
        return 1.0 + (self.trim_code - mid) * self.trim_lsb_frac + self.trim_bow_frac * (u * u)

    @property
    def psrr_linear(self) -> float:
        """DC supply feedthrough linear gain (V/V) from ``psrr_dc_db``."""
        if self.psrr_dc_db > 0.0:
            return float(10.0 ** (-self.psrr_dc_db / 20.0))
        return self.effective_line_reg_v_per_v

    @property
    def effective_line_reg_v_per_v(self) -> float:
        """Resolved DC line regulation sensitivity (V/V)."""
        if self.line_reg_v_per_v is not None:
            return float(self.line_reg_v_per_v)
        return float(10.0 ** (-self.psrr_dc_db / 20.0)) if self.psrr_dc_db > 0.0 else 0.0


def kuijk_1v25_preset() -> BgrConfig:
    """Return the conventional Kuijk ~1.25 V voltage-mode BGR preset (3.3 V rail)."""
    return BgrConfig(
        topology=BgrTopology.KUIJK,
        t0_c=27.0,
        vg0_v=1.185,
        vbe0_v=0.65,
        eta=3.5,
        alpha=1.0,
        n_area_ratio=8.0,
        r1_tc_ppm_per_k=20.0,
        r2_tc_ppm_per_k=25.0,
        r3_tc_ppm_per_k=25.0,
        vos_v=1.0e-4,
        out_scale=1.0,
        i_branch_a=3.0e-6,
        trim_bits=7,
        trim_code=64,
        trim_span_fraction=0.05,
        vdd_nom_v=3.3,
        v_headroom_v=0.35,
        v_dropout_smooth_v=0.02,
        psrr_dc_db=60.0,
        line_pole_hz=1.0e5,
        psrr_zero_hz=1.0e3,
        psrr_order=1,
        r_out_ohm=10.0,
        iq_a=30.0e-6,
        iq_off_a=50.0e-12,
        tau_start_s=50.0e-6,
        loop_gain_dc_db=70.0,
        loop_p1_hz=1.0e3,
        loop_p2_hz=4.5e6,
        loop_p3_hz=25.0e6,
        loop_z1_hz=0.0,
        sigma_n_area_frac=0.015,
        sigma_vos_v=0.8e-3,
        sigma_r_ratio_frac=0.005,
        sigma_r3_scale_frac=0.002,
        noise=BgrNoiseConfig(
            en_white_v_per_sqrt_hz=25.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=200.0e-9,
            en_flicker_ef=1.0,
        ),
    )


def banba_0v6_preset() -> BgrConfig:
    """Return a generic 180 nm CMOS current-mode Banba ~0.6 V sub-bandgap preset (1.8 V rail).

    Uses representative textbook silicon BJT and matched negative-TC high-resistance
    poly resistor parameters (``vg0=1.15 V``, ``vbe0=0.68 V``, ``eta=4.2``, ``alpha=0``,
    ``N=8``, ``r_tc=-250 ppm/K``, ``out_scale=0.47626``) for sub-1-V operation.
    """
    return BgrConfig(
        topology=BgrTopology.BANBA,
        t0_c=27.0,
        vg0_v=1.15,
        vbe0_v=0.68,
        eta=4.2,
        alpha=0.0,
        n_area_ratio=8.0,
        r1_tc_ppm_per_k=-250.0,
        r2_tc_ppm_per_k=-250.0,
        r3_tc_ppm_per_k=-250.0,
        vos_v=1.0e-4,
        out_scale=0.47626,
        i_branch_a=3.0e-6,
        trim_bits=7,
        trim_code=64,
        trim_span_fraction=0.05,
        vdd_nom_v=1.8,
        v_headroom_v=0.55,
        v_dropout_smooth_v=0.02,
        psrr_dc_db=55.0,
        line_pole_hz=1.0e5,
        psrr_zero_hz=2.0e3,
        psrr_order=1,
        r_out_ohm=20.0,
        iq_a=45.0e-6,
        iq_off_a=50.0e-12,
        tau_start_s=50.0e-6,
        loop_gain_dc_db=66.0,
        loop_p1_hz=1.0e3,
        loop_p2_hz=3.0e6,
        loop_p3_hz=15.0e6,
        loop_z1_hz=0.0,
        sigma_n_area_frac=0.015,
        sigma_vos_v=1.2e-3,
        sigma_r_ratio_frac=0.008,
        sigma_r3_scale_frac=0.005,
        noise=BgrNoiseConfig(
            en_white_v_per_sqrt_hz=20.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=150.0e-9,
            en_flicker_ef=1.0,
        ),
    )


def brokaw_1v22_preset() -> BgrConfig:
    """Return the classic Brokaw ~1.22 V 2-BJT bandgap preset (3.3 V rail).

    In a Brokaw cell, both equal BJT emitter currents sum through the shared
    tail resistor :math:`R_2`, giving :math:`V_{bgr} = V_{BE} + 2(R_2/R_1)\\Delta V_{BE}`
    and halving the required physical resistor ratio :math:`R_2/R_1 \\approx 5.4`.
    """
    return BgrConfig(
        topology=BgrTopology.BROKAW,
        t0_c=27.0,
        vg0_v=1.165,
        vbe0_v=0.64,
        eta=3.2,
        alpha=1.0,
        n_area_ratio=8.0,
        r1_tc_ppm_per_k=25.0,
        r2_tc_ppm_per_k=25.0,
        r3_tc_ppm_per_k=25.0,
        vos_v=1.0e-4,
        out_scale=1.0,
        i_branch_a=5.0e-6,
        trim_bits=7,
        trim_code=64,
        trim_span_fraction=0.05,
        vdd_nom_v=3.3,
        v_headroom_v=0.40,
        v_dropout_smooth_v=0.02,
        psrr_dc_db=62.0,
        line_pole_hz=1.2e5,
        psrr_zero_hz=1.5e3,
        psrr_order=1,
        r_out_ohm=8.0,
        iq_a=40.0e-6,
        iq_off_a=50.0e-12,
        tau_start_s=45.0e-6,
        loop_gain_dc_db=68.0,
        loop_p1_hz=1.2e3,
        loop_p2_hz=5.0e6,
        loop_p3_hz=28.0e6,
        loop_z1_hz=0.0,
        sigma_n_area_frac=0.015,
        sigma_vos_v=0.8e-3,
        sigma_r_ratio_frac=0.005,
        sigma_r3_scale_frac=0.002,
        noise=BgrNoiseConfig(
            en_white_v_per_sqrt_hz=22.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=180.0e-9,
            en_flicker_ef=1.0,
        ),
    )


def curvature_compensated_preset() -> BgrConfig:
    """Return a 2nd-order curvature-compensated ~1.0 V Malcovati-style BGR preset (1.8 V rail).

    Combines Malcovati/Rincon-Mora 2nd-order curvature compensation (``curv_comp_gain``),
    quadratic poly resistor TC2 (``r1/r2/r3_tc2_ppm_per_k2``), finite parasitic vertical PNP
    ``beta(T)`` with base-current error, and blended PTAT/CTAT bias current (``ibias_ptat_frac``),
    achieving box TC < 2 ppm/K across [-40, 125] °C.
    """
    return BgrConfig(
        topology=BgrTopology.MALCOVATI,
        t0_c=27.0,
        vg0_v=1.185,
        vbe0_v=0.65,
        eta=3.5,
        alpha=1.0,
        n_area_ratio=8.0,
        r1_tc_ppm_per_k=20.0,
        r2_tc_ppm_per_k=25.0,
        r3_tc_ppm_per_k=25.0,
        r1_tc2_ppm_per_k2=0.15,
        r2_tc2_ppm_per_k2=0.18,
        r3_tc2_ppm_per_k2=0.18,
        curv_comp_gain=1.02,
        beta_0=8.0,
        beta_xtb=1.5,
        r_base_err_ohm=2.0e3,
        vos_v=1.0e-4,
        out_scale=0.8572,
        i_branch_a=4.0e-6,
        ibias_ptat_frac=0.60,
        trim_bits=7,
        trim_code=64,
        trim_span_fraction=0.05,
        vdd_nom_v=1.8,
        v_headroom_v=0.35,
        v_dropout_smooth_v=0.02,
        psrr_dc_db=65.0,
        line_pole_hz=1.0e5,
        psrr_zero_hz=1.0e3,
        psrr_order=1,
        r_out_ohm=10.0,
        iq_a=35.0e-6,
        iq_off_a=50.0e-12,
        tau_start_s=50.0e-6,
        loop_gain_dc_db=72.0,
        loop_p1_hz=1.0e3,
        loop_p2_hz=4.5e6,
        loop_p3_hz=25.0e6,
        loop_z1_hz=0.0,
        sigma_n_area_frac=0.015,
        sigma_vos_v=0.8e-3,
        sigma_r_ratio_frac=0.005,
        sigma_r3_scale_frac=0.002,
        noise=BgrNoiseConfig(
            en_white_v_per_sqrt_hz=20.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=160.0e-9,
            en_flicker_ef=1.0,
        ),
    )


def malcovati_1v0_preset() -> BgrConfig:
    """Alias for :func:`curvature_compensated_preset` (~1.0 V Malcovati-style BGR)."""
    return curvature_compensated_preset()


def get_preset(name: str) -> BgrConfig:
    """Return a named topology preset (``kuijk``, ``banba``, ``brokaw``, or ``malcovati``)."""
    key = name.strip().lower()
    if key in ("kuijk", "kuijk_1v25", "1v25"):
        return kuijk_1v25_preset()
    if key in ("banba", "banba_0v6", "0v6"):
        return banba_0v6_preset()
    if key in ("brokaw", "brokaw_1v22", "1v22"):
        return brokaw_1v22_preset()
    if key in ("malcovati", "malcovati_1v0", "1v0", "curvature", "curvature_compensated"):
        return curvature_compensated_preset()
    raise ValueError(
        f"Unknown BGR preset '{name}'; expected 'kuijk', 'banba', 'brokaw', or 'malcovati'."
    )


def with_physical_noise(cfg: BgrConfig, **noise_overrides: object) -> BgrConfig:
    """Return a copy of ``cfg`` with device-level two-path physical noise enabled."""
    from dataclasses import replace

    noise = replace(cfg.noise, mode=NoiseModelMode.PHYSICAL, **noise_overrides)
    return replace(cfg, noise=noise)
