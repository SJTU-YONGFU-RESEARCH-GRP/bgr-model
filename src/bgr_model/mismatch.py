"""Monte Carlo mismatch characterization (BJT area, op-amp Vos, resistors) & pre/post-trim sigma."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig
from bgr_model.core import dc_vref
from bgr_model.physics import invert_smooth_dropout, smooth_dropout, trim_factor_for_code
from bgr_model.plot_style import (
    FIGSIZE,
    LABEL_SIZE,
    LINE_COLORS,
    LINEWIDTH_MAIN,
    LINEWIDTH_SECONDARY,
    TITLE_SIZE,
    apply_rcparams,
    apply_style,
)

# Generic post-trim Monte Carlo qualification gates (TT MC32, 7-bit R3out trim)
TRIM_QUAL_SPEC = {
    "corner": "TT_MC32",
    "seed": 42,
    "n_samples": 32,
    "gate_sigma_mv": 1.0,
    "gate_window_mv": 3.0,
}


@dataclass(frozen=True)
class MismatchDraw:
    """One deterministic physical Monte Carlo sample perturbation."""

    sample_idx: int
    n_area_ratio: float
    r2_over_r1: float
    out_scale: float
    vos_v: float


class MismatchResult(TypedDict):
    """Monte Carlo mismatch simulation bundle (pre-trim vs post-trim)."""

    sample_idx: NDArray[np.float64]
    n_area_ratio: NDArray[np.float64]
    r2_over_r1: NDArray[np.float64]
    out_scale: NDArray[np.float64]
    vos_v: NDArray[np.float64]
    vref_untrimmed_v: NDArray[np.float64]
    trim_code_opt: NDArray[np.float64]
    vref_trimmed_v: NDArray[np.float64]
    err_untrimmed_mv: NDArray[np.float64]
    err_trimmed_mv: NDArray[np.float64]
    n_samples: int
    seed: int
    vref_target_v: float
    mean_untrimmed_v: float
    mean_trimmed_v: float
    sigma_untrimmed_mv: float
    sigma_trimmed_mv: float
    sigma_reduction_ratio: float
    max_abs_err_untrimmed_mv: float
    max_abs_err_trimmed_mv: float
    within_3mv_untrimmed: int
    within_3mv_trimmed: int
    passes_sigma_gate: bool
    passes_window_gate: bool
    source: str


def generate_mismatch_draws(
    cfg: BgrConfig,
    *,
    n_samples: int | None = None,
    seed: int | None = None,
) -> list[MismatchDraw]:
    """Generate deterministic Gaussian BJT/op-amp/resistor mismatch draws."""
    count = cfg.sweep.mismatch_samples if n_samples is None else int(n_samples)
    if count < 2:
        raise ValueError("n_samples must be >= 2 for statistical mismatch analysis")
    rng_seed = cfg.sweep.mismatch_seed if seed is None else int(seed)
    rng = np.random.default_rng(rng_seed)

    m0_nom = cfg.effective_r2_over_r1
    draws: list[MismatchDraw] = []
    for idx in range(count):
        dn = float(rng.normal(0.0, cfg.sigma_n_area_frac))
        dm = float(rng.normal(0.0, cfg.sigma_r_ratio_frac))
        dr3 = float(rng.normal(0.0, cfg.sigma_r3_scale_frac))
        dvos = float(rng.normal(0.0, cfg.sigma_vos_v))
        draws.append(
            MismatchDraw(
                sample_idx=idx,
                n_area_ratio=max(cfg.n_area_ratio * (1.0 + dn), 1.05),
                r2_over_r1=max(m0_nom * (1.0 + dm), 0.1),
                out_scale=max(cfg.out_scale * (1.0 + dr3), 0.05),
                vos_v=cfg.vos_v + dvos,
            )
        )
    return draws


def apply_mismatch_draw(cfg: BgrConfig, draw: MismatchDraw, *, trim_code: int) -> BgrConfig:
    """Return a sample ``BgrConfig`` with the physical mismatch draw and integer trim code."""
    return replace(
        cfg,
        n_area_ratio=draw.n_area_ratio,
        r2_over_r1=draw.r2_over_r1,
        out_scale=draw.out_scale,
        vos_v=draw.vos_v,
        trim_code=int(trim_code),
    )


def select_optimal_trim_code(
    cfg: BgrConfig,
    vref_untrimmed_v: float,
    vref_target_v: float,
    *,
    vdd_v: float | None = None,
) -> int:
    """Select the single-point room-temperature integer trim code closest to ``vref_target_v``.

    Accounts for smooth supply dropout compression by analytically inverting
    :func:`smooth_dropout` on the measured untrimmed output, scaling the
    pre-limiter core voltage by ``K_trim(code) / K_trim(center)``, and
    re-applying smooth dropout at ``vdd_v``.
    """
    n_codes = 1 << cfg.trim_bits
    center_code = cfg.trim_center_code
    k_center = trim_factor_for_code(cfg, float(center_code))
    if vref_untrimmed_v <= 0.0 or cfg.trim_span_fraction == 0.0 or k_center <= 0.0:
        return center_code
    vdd = cfg.vdd_nom_v if vdd_v is None else float(vdd_v)
    v_line_off = cfg.effective_line_reg_v_per_v * (vdd - cfg.vdd_nom_v)
    v_dc_untrimmed = invert_smooth_dropout(
        vref_untrimmed_v,
        vdd,
        v_headroom_v=cfg.v_headroom_v,
        sigma_v=cfg.v_dropout_smooth_v,
    )
    v_bgr_untrimmed = v_dc_untrimmed - v_line_off
    if v_bgr_untrimmed <= 0.0:
        v_bgr_untrimmed = vref_untrimmed_v

    best_code = center_code
    best_err = float("inf")
    for code in range(n_codes):
        k_ratio = trim_factor_for_code(cfg, float(code)) / k_center
        v_dc_cand = v_bgr_untrimmed * k_ratio + v_line_off
        v_pred = smooth_dropout(
            v_dc_cand,
            vdd,
            v_headroom_v=cfg.v_headroom_v,
            sigma_v=cfg.v_dropout_smooth_v,
        )
        err = abs(v_pred - vref_target_v)
        if err < best_err:
            best_err = err
            best_code = code
    return best_code


def build_mismatch_result(
    cfg: BgrConfig,
    draws: list[MismatchDraw],
    vref_untrimmed_v: NDArray[np.float64],
    trim_code_opt: NDArray[np.float64],
    vref_trimmed_v: NDArray[np.float64],
    *,
    vref_target_v: float,
    seed: int,
    source: str,
) -> MismatchResult:
    """Assemble pre/post-trim Monte Carlo statistics and evaluate trim qualification gates."""
    v_u = np.asarray(vref_untrimmed_v, dtype=np.float64)
    codes = np.asarray(trim_code_opt, dtype=np.float64)
    v_t = np.asarray(vref_trimmed_v, dtype=np.float64)
    n_samples = len(draws)
    if not (len(v_u) == len(codes) == len(v_t) == n_samples):
        raise ValueError("mismatch vector lengths must match number of draws")

    err_u_mv = (v_u - vref_target_v) * 1.0e3
    err_t_mv = (v_t - vref_target_v) * 1.0e3
    ddof = 1 if n_samples > 1 else 0
    sigma_u_mv = float(np.std(v_u, ddof=ddof) * 1.0e3)
    sigma_t_mv = float(np.std(v_t, ddof=ddof) * 1.0e3)
    reduction = (sigma_u_mv / sigma_t_mv) if sigma_t_mv > 1.0e-12 else float("inf")

    window_mv = float(TRIM_QUAL_SPEC["gate_window_mv"])
    within_u = int(np.sum(np.abs(err_u_mv) <= window_mv))
    within_t = int(np.sum(np.abs(err_t_mv) <= window_mv))

    return MismatchResult(
        sample_idx=np.array([float(d.sample_idx) for d in draws], dtype=np.float64),
        n_area_ratio=np.array([d.n_area_ratio for d in draws], dtype=np.float64),
        r2_over_r1=np.array([d.r2_over_r1 for d in draws], dtype=np.float64),
        out_scale=np.array([d.out_scale for d in draws], dtype=np.float64),
        vos_v=np.array([d.vos_v for d in draws], dtype=np.float64),
        vref_untrimmed_v=v_u,
        trim_code_opt=codes,
        vref_trimmed_v=v_t,
        err_untrimmed_mv=err_u_mv,
        err_trimmed_mv=err_t_mv,
        n_samples=n_samples,
        seed=int(seed),
        vref_target_v=float(vref_target_v),
        mean_untrimmed_v=float(np.mean(v_u)),
        mean_trimmed_v=float(np.mean(v_t)),
        sigma_untrimmed_mv=sigma_u_mv,
        sigma_trimmed_mv=sigma_t_mv,
        sigma_reduction_ratio=float(reduction),
        max_abs_err_untrimmed_mv=float(np.max(np.abs(err_u_mv))),
        max_abs_err_trimmed_mv=float(np.max(np.abs(err_t_mv))),
        within_3mv_untrimmed=within_u,
        within_3mv_trimmed=within_t,
        passes_sigma_gate=bool(sigma_t_mv <= float(TRIM_QUAL_SPEC["gate_sigma_mv"])),
        passes_window_gate=bool(within_t == n_samples),
        source=source,
    )


def simulate_mismatch(
    cfg: BgrConfig,
    *,
    n_samples: int | None = None,
    seed: int | None = None,
) -> MismatchResult:
    """Run Monte Carlo BJT/op-amp/resistor mismatch with single-point 7-bit trim in Python."""
    rng_seed = cfg.sweep.mismatch_seed if seed is None else int(seed)
    draws = generate_mismatch_draws(cfg, n_samples=n_samples, seed=rng_seed)
    center_code = cfg.trim_center_code
    v_target = dc_vref(replace(cfg, trim_code=center_code))

    v_untrimmed = np.array(
        [dc_vref(apply_mismatch_draw(cfg, d, trim_code=center_code)) for d in draws],
        dtype=np.float64,
    )
    opt_codes = np.array(
        [float(select_optimal_trim_code(cfg, float(vu), v_target)) for vu in v_untrimmed],
        dtype=np.float64,
    )
    v_trimmed = np.array(
        [
            dc_vref(apply_mismatch_draw(cfg, d, trim_code=int(code)))
            for d, code in zip(draws, opt_codes, strict=True)
        ],
        dtype=np.float64,
    )
    return build_mismatch_result(
        cfg,
        draws,
        v_untrimmed,
        opt_codes,
        v_trimmed,
        vref_target_v=v_target,
        seed=rng_seed,
        source="python",
    )


class MismatchOverTempResult(TypedDict):
    """Post-trim full-temperature Monte Carlo mismatch evaluation bundle."""

    sample_idx: NDArray[np.float64]
    temp_c: NDArray[np.float64]
    trim_code_opt: NDArray[np.float64]
    vref_untrimmed_t0_v: NDArray[np.float64]
    vref_trimmed_t0_v: NDArray[np.float64]
    vref_trimmed_matrix_v: NDArray[np.float64]
    tc_box_ppm_per_k: NDArray[np.float64]
    max_abs_err_over_temp_mv: NDArray[np.float64]
    vref_target_v: float
    n_samples: int
    seed: int
    sigma_trimmed_t0_mv: float
    tc_mean_ppm_per_k: float
    tc_sigma_ppm_per_k: float
    tc_max_ppm_per_k: float
    worst_case_err_mv: float
    worst_case_err_pct: float
    source: str


def simulate_mismatch_over_temp(
    cfg: BgrConfig,
    *,
    n_samples: int | None = None,
    seed: int | None = None,
    temps_c: Sequence[float] | None = None,
) -> MismatchOverTempResult:
    """Lock 7-bit trim codes at ``T0`` (27 °C) and evaluate each MC sample over temperature.

    Quantifies post-trim box TC distribution (mean/sigma/max ppm/K) and worst-case
    full-temperature error across all Monte Carlo samples.
    """
    rng_seed = cfg.sweep.mismatch_seed if seed is None else int(seed)
    draws = generate_mismatch_draws(cfg, n_samples=n_samples, seed=rng_seed)
    n_count = len(draws)
    center_code = cfg.trim_center_code
    v_target = dc_vref(replace(cfg, trim_code=center_code), temp_c=cfg.t0_c)

    if temps_c is None:
        grid = np.linspace(cfg.sweep.temp_start_c, cfg.sweep.temp_stop_c, 17, dtype=np.float64)
        t_vec = np.unique(np.sort(np.append(grid, float(cfg.t0_c))))
    else:
        t_vec = np.unique(np.sort(np.asarray(temps_c, dtype=np.float64)))
        if len(t_vec) < 2:
            raise ValueError("temps_c must contain at least 2 distinct temperatures")

    t_span = float(t_vec[-1] - t_vec[0])
    v_u_t0 = np.empty(n_count, dtype=np.float64)
    opt_codes = np.empty(n_count, dtype=np.float64)
    v_t_t0 = np.empty(n_count, dtype=np.float64)
    v_matrix = np.empty((n_count, len(t_vec)), dtype=np.float64)
    tc_arr = np.empty(n_count, dtype=np.float64)
    max_err_mv_arr = np.empty(n_count, dtype=np.float64)

    for i, draw in enumerate(draws):
        cfg_u = apply_mismatch_draw(cfg, draw, trim_code=center_code)
        vu = dc_vref(cfg_u, temp_c=cfg.t0_c)
        code = select_optimal_trim_code(cfg, vu, v_target)
        cfg_t = apply_mismatch_draw(cfg, draw, trim_code=code)

        v_u_t0[i] = vu
        opt_codes[i] = float(code)
        v_t_t0[i] = dc_vref(cfg_t, temp_c=cfg.t0_c)

        trace = np.array([dc_vref(cfg_t, temp_c=float(t)) for t in t_vec], dtype=np.float64)
        v_matrix[i, :] = trace
        v_mean = float(np.mean(trace))
        tc_arr[i] = (
            1.0e6 * float(np.max(trace) - np.min(trace)) / (v_mean * t_span)
            if (v_mean > 0.0 and t_span > 0.0)
            else 0.0
        )
        max_err_mv_arr[i] = float(np.max(np.abs(trace - v_target)) * 1.0e3)

    ddof = 1 if n_count > 1 else 0
    worst_err_mv = float(np.max(max_err_mv_arr))
    worst_err_pct = (100.0 * worst_err_mv * 1.0e-3 / v_target) if v_target > 0.0 else 0.0

    return MismatchOverTempResult(
        sample_idx=np.array([float(d.sample_idx) for d in draws], dtype=np.float64),
        temp_c=t_vec,
        trim_code_opt=opt_codes,
        vref_untrimmed_t0_v=v_u_t0,
        vref_trimmed_t0_v=v_t_t0,
        vref_trimmed_matrix_v=v_matrix,
        tc_box_ppm_per_k=tc_arr,
        max_abs_err_over_temp_mv=max_err_mv_arr,
        vref_target_v=float(v_target),
        n_samples=n_count,
        seed=int(rng_seed),
        sigma_trimmed_t0_mv=float(np.std(v_t_t0, ddof=ddof) * 1.0e3),
        tc_mean_ppm_per_k=float(np.mean(tc_arr)),
        tc_sigma_ppm_per_k=float(np.std(tc_arr, ddof=ddof)),
        tc_max_ppm_per_k=float(np.max(tc_arr)),
        worst_case_err_mv=worst_err_mv,
        worst_case_err_pct=float(worst_err_pct),
        source="python",
    )


def plot_mismatch_hist(result: MismatchResult, path: Path) -> Path:
    """Plot pre-trim vs post-trim error histogram with +/-3 mV window (1 figure/SVG)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    err_u = result["err_untrimmed_mv"]
    err_t = result["err_trimmed_mv"]
    span = max(float(np.max(np.abs(err_u))), 4.0) * 1.15
    bins = np.linspace(-span, span, 25)
    ax.hist(
        err_u,
        bins=bins,
        color=LINE_COLORS["primary"],
        alpha=0.55,
        edgecolor=LINE_COLORS["primary"],
        linewidth=1.5,
        label=f"Untrimmed (σ = {result['sigma_untrimmed_mv']:.3f} mV)",
    )
    ax.hist(
        err_t,
        bins=bins,
        color=LINE_COLORS["secondary"],
        alpha=0.75,
        edgecolor=LINE_COLORS["secondary"],
        linewidth=1.5,
        label=f"7-bit Trimmed (σ = {result['sigma_trimmed_mv']:.3f} mV)",
    )
    ax.axvline(
        -3.0,
        color=LINE_COLORS["tertiary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label="±3.0 mV spec window",
    )
    ax.axvline(3.0, color=LINE_COLORS["tertiary"], lw=LINEWIDTH_SECONDARY, ls="--")
    ax.set_xlabel("Vref Error vs Nominal Target (mV)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Sample Count", fontsize=LABEL_SIZE)
    ax.set_title(
        f"Bandgap Monte Carlo Mismatch (N={result['n_samples']}, Pre vs Post 7-bit Trim)",
        fontsize=TITLE_SIZE,
    )
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mismatch_samples(result: MismatchResult, path: Path) -> Path:
    """Plot per-sample Vref error before and after 7-bit trim (1 standalone figure/SVG)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    idx = result["sample_idx"]
    ax.plot(
        idx,
        result["err_untrimmed_mv"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_SECONDARY,
        marker="o",
        markersize=5,
        label=f"Untrimmed ({result['within_3mv_untrimmed']}/{result['n_samples']} in ±3 mV)",
    )
    ax.plot(
        idx,
        result["err_trimmed_mv"],
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_MAIN,
        marker="s",
        markersize=5,
        label=f"Trimmed ({result['within_3mv_trimmed']}/{result['n_samples']} in ±3 mV)",
    )
    ax.axhline(
        3.0,
        color=LINE_COLORS["tertiary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label="±3.0 mV window",
    )
    ax.axhline(-3.0, color=LINE_COLORS["tertiary"], lw=LINEWIDTH_SECONDARY, ls="--")
    ax.set_xlabel("Monte Carlo Sample Index", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref Error vs Target (mV)", fontsize=LABEL_SIZE)
    ax.set_title("Per-Sample Mismatch Suppression via 7-bit R3out Trim", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
