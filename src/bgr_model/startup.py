"""POR-gated startup transient and zero-current deadlock escape characterization."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from bgr_model.config import BgrConfig
from bgr_model.core import dc_vref, quiescent_current_a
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


class StartupResult(TypedDict):
    """Startup transient simulation bundle."""

    time_s: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    vref_target_v: float
    vref_final_v: float
    t_por_release_s: float
    t_settle_s: float
    settled: bool
    overshoot_v: float
    source: str


class DeadlockEscapeResult(TypedDict):
    """POR startup deadlock-hold, release escape, and brownout recovery bundle."""

    time_s: NDArray[np.float64]
    vref_v: NDArray[np.float64]
    idd_a: NDArray[np.float64]
    vref_target_v: float
    vref_pre_por_max_v: float
    vref_first_settled_v: float
    vref_brownout_min_v: float
    vref_recovered_v: float
    iq_off_a: float
    iq_active_a: float
    held_in_por: bool
    escaped_first: bool
    collapsed_in_brownout: bool
    escaped_after_brownout: bool
    leakage_ok: bool
    passed: bool
    source: str


def _compute_settle_time_after_release(
    time_s: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    v_target: float,
    t_release_s: float,
    epsilon_frac: float,
) -> tuple[float, bool]:
    """Return ``(t_settle_s, settled)`` relative to independent DC target ``v_target``.

    Explicitly marks non-convergence (``(nan, False)``) when no post-release samples
    exist, samples are non-finite, or the waveform remains outside the settling band
    at the end of the simulation window.
    """
    if not math.isfinite(v_target):
        return math.nan, False
    band = max(abs(v_target) * epsilon_frac, 1.0e-9)
    mask = time_s >= t_release_s
    t_post = time_s[mask]
    v_post = vref_v[mask]
    if len(t_post) == 0 or not np.all(np.isfinite(v_post)):
        return math.nan, False
    err = np.abs(v_post - v_target)
    outside = np.where(err > band)[0]
    if len(outside) == 0:
        return 0.0, True
    last_out = int(outside[-1])
    if last_out + 1 >= len(t_post):
        return math.nan, False
    e0 = float(err[last_out])
    e1 = float(err[last_out + 1])
    t0 = float(t_post[last_out])
    t1 = float(t_post[last_out + 1])
    if abs(e0 - e1) <= 1.0e-30:
        return max(t1 - t_release_s, 0.0), True
    frac = (e0 - band) / (e0 - e1)
    t_cross = t0 + frac * (t1 - t0)
    return max(t_cross - t_release_s, 0.0), True


def build_startup_result(
    cfg: BgrConfig,
    time_s: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    *,
    source: str,
) -> StartupResult:
    """Compute scalar startup metrics from simulated ``(time_s, vref_v)``."""
    t = np.asarray(time_s, dtype=np.float64)
    v = np.asarray(vref_v, dtype=np.float64)
    if t.shape != v.shape or len(t) == 0:
        raise ValueError("time_s and vref_v must be non-empty 1-D arrays of equal shape")
    order = np.argsort(t)
    t = t[order]
    v = v[order]
    v_target = dc_vref(cfg)
    v_final = float(v[-1])
    overshoot = float(max(0.0, float(np.max(v)) - v_target))
    t_rel = cfg.sweep.por_release_s
    t_settle, settled = _compute_settle_time_after_release(
        t,
        v,
        v_target=v_target,
        t_release_s=t_rel,
        epsilon_frac=cfg.sweep.settle_epsilon_frac,
    )
    return StartupResult(
        time_s=t,
        vref_v=v,
        vref_target_v=v_target,
        vref_final_v=v_final,
        t_por_release_s=t_rel,
        t_settle_s=t_settle,
        settled=settled,
        overshoot_v=overshoot,
        source=source,
    )


def simulate_startup(cfg: BgrConfig) -> StartupResult:
    """Simulate POR-released bandgap startup transient in Python."""
    time_s = np.linspace(
        0.0,
        cfg.sweep.startup_duration_s,
        cfg.sweep.startup_points,
        dtype=np.float64,
    )
    v_target = dc_vref(cfg)
    t_rel = cfg.sweep.por_release_s
    tau = max(cfg.tau_start_s, 1.0e-12)
    dt = np.maximum(time_s - t_rel, 0.0)
    alpha = np.where(time_s > t_rel, 1.0 - np.exp(-dt / tau), 0.0)
    vref_v = (v_target * alpha + cfg.v_init_v * (1.0 - alpha)).astype(np.float64)
    return build_startup_result(cfg, time_s, vref_v, source="python")


def build_deadlock_escape_result(
    cfg: BgrConfig,
    time_s: NDArray[np.float64],
    vref_v: NDArray[np.float64],
    idd_a: NDArray[np.float64],
    *,
    t_por_release_s: float,
    t_brownout_start_s: float,
    t_brownout_end_s: float,
    source: str,
) -> DeadlockEscapeResult:
    """Evaluate POR zero-current deadlock hold, escape, and brownout recovery.

    Off-state POR leakage ``iq_off_a`` is sampled strictly from the simulated supply
    current waveform ``idd_a`` over the pre-POR hold window ``0 <= t < t_por_release_s``
    (never substituted from analytical config parameters).
    """
    t = np.asarray(time_s, dtype=np.float64)
    v = np.asarray(vref_v, dtype=np.float64)
    idd = np.asarray(idd_a, dtype=np.float64)
    if t.shape != v.shape or t.shape != idd.shape or len(t) == 0:
        raise ValueError("time_s, vref_v, and idd_a must be non-empty 1-D arrays of equal shape")
    order = np.argsort(t)
    t = t[order]
    v = v[order]
    idd = idd[order]

    v_target = dc_vref(cfg)
    pre_mask = (t >= 0.0) & (t < t_por_release_s)
    if np.any(pre_mask) and np.all(np.isfinite(v[pre_mask])):
        v_pre_max = float(np.max(np.abs(v[pre_mask] - cfg.v_init_v)))
        held = bool(v_pre_max <= 1.0e-3)
    else:
        v_pre_max = math.nan
        held = False

    if np.any(pre_mask) and np.all(np.isfinite(idd[pre_mask])):
        idd_pre = idd[pre_mask]
        iq_off = float(np.max(idd_pre))
        iq_off_min = float(np.min(idd_pre))
        leak_ok = bool(iq_off_min > 0.0 and iq_off <= 100.0e-12)
    else:
        iq_off = math.nan
        leak_ok = False

    v_first = float(np.interp(t_brownout_start_s, t, v))
    iq_active = float(np.interp(t_brownout_start_s, t, idd))
    brown_mask = (t >= t_brownout_start_s) & (t <= t_brownout_end_s)
    if np.any(brown_mask) and np.all(np.isfinite(v[brown_mask])):
        v_brown_min = float(np.min(v[brown_mask]))
        collapsed = bool(v_brown_min <= 0.25 * v_target)
    else:
        v_brown_min = math.nan
        collapsed = False

    v_recov = float(v[-1])
    escaped_1 = bool(
        math.isfinite(v_first)
        and abs(v_first - v_target) / max(abs(v_target), 1.0e-9) <= 0.005
    )
    escaped_2 = bool(
        math.isfinite(v_recov)
        and abs(v_recov - v_target) / max(abs(v_target), 1.0e-9) <= 0.005
    )

    return DeadlockEscapeResult(
        time_s=t,
        vref_v=v,
        idd_a=idd,
        vref_target_v=v_target,
        vref_pre_por_max_v=v_pre_max,
        vref_first_settled_v=v_first,
        vref_brownout_min_v=v_brown_min,
        vref_recovered_v=v_recov,
        iq_off_a=iq_off,
        iq_active_a=iq_active,
        held_in_por=held,
        escaped_first=escaped_1,
        collapsed_in_brownout=collapsed,
        escaped_after_brownout=escaped_2,
        leakage_ok=leak_ok,
        passed=bool(held and escaped_1 and collapsed and escaped_2 and leak_ok),
        source=source,
    )


def simulate_por_deadlock_escape(
    cfg: BgrConfig,
    *,
    t_por_release_s: float | None = None,
    t_brownout_start_s: float = 380.0e-6,
    t_brownout_end_s: float = 520.0e-6,
    t_stop_s: float = 900.0e-6,
    n_points: int = 1801,
) -> DeadlockEscapeResult:
    """Simulate POR deadlock hold, release escape, brownout reset, and re-escape in Python."""
    t_rel = cfg.sweep.por_release_s if t_por_release_s is None else float(t_por_release_s)
    time_s = np.linspace(0.0, t_stop_s, n_points, dtype=np.float64)
    tau = max(cfg.tau_start_s, 1.0e-12)
    v_target = dc_vref(cfg)

    # Exact piecewise solution of tau * d(alpha)/dt + alpha = u(t)
    alpha = np.zeros_like(time_s)
    a_cur = 0.0
    for idx in range(1, len(time_s)):
        t_prev = float(time_s[idx - 1])
        t_now = float(time_s[idx])
        dt = t_now - t_prev
        t_mid = 0.5 * (t_prev + t_now)
        por_released = (t_mid >= t_rel and t_mid < t_brownout_start_s) or (
            t_mid >= t_brownout_end_s
        )
        u_val = 1.0 if por_released else 0.0
        a_cur = u_val + (a_cur - u_val) * float(np.exp(-dt / tau))
        alpha[idx] = min(1.0, max(0.0, a_cur))

    vref_v = (v_target * alpha + cfg.v_init_v * (1.0 - alpha)).astype(np.float64)
    iq_active_cfg = quiescent_current_a(cfg, por_high=False)
    iq_off_cfg = quiescent_current_a(cfg, por_high=True)
    idd_a = (alpha * iq_active_cfg + (1.0 - alpha) * iq_off_cfg).astype(np.float64)
    return build_deadlock_escape_result(
        cfg,
        time_s,
        vref_v,
        idd_a,
        t_por_release_s=t_rel,
        t_brownout_start_s=t_brownout_start_s,
        t_brownout_end_s=t_brownout_end_s,
        source="python",
    )


def plot_startup(result: StartupResult, path: Path) -> Path:
    """Plot POR-released startup waveform (1 figure per SVG file)."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["time_s"] * 1.0e6,
        result["vref_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vref(t)",
    )
    ax.axvline(
        result["t_por_release_s"] * 1.0e6,
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_SECONDARY,
        ls="--",
        label=f"POR release = {result['t_por_release_s'] * 1.0e6:.1f} µs",
    )
    ax.set_xlabel("Time (µs)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Vref (V)", fontsize=LABEL_SIZE)
    ax.set_title("Bandgap POR-Gated Startup Transient", fontsize=TITLE_SIZE)
    ax.legend(loc="best")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
