"""Scalar metric extractors for ``bgr_metrics.json``."""

from __future__ import annotations

from typing import Any

from bgr_model.dropout import DropoutResult
from bgr_model.line_reg import LineRegResult
from bgr_model.load_reg import LoadRegResult
from bgr_model.mismatch import MismatchResult
from bgr_model.noise import NoiseSimulationResult
from bgr_model.psrr import PsrrSimulationResult
from bgr_model.pvt import PvtEnvelopeResult as PvtEnvelopeResult
from bgr_model.pvt import pvt_metrics as pvt_metrics
from bgr_model.stability import StabilityResult
from bgr_model.startup import StartupResult
from bgr_model.temp import TempSweepResult
from bgr_model.trim import TrimSweepResult


def temp_metrics(result: TempSweepResult) -> dict[str, Any]:
    """Extract scalar temperature sweep metrics."""
    return {
        "vref_at_t0_v": result["vref_at_t0_v"],
        "tc_box_ppm_per_k": result["tc_box_ppm_per_k"],
        "curvature_span_v": result["curvature_span_v"],
        "vref_min_v": result["vref_min_v"],
        "vref_max_v": result["vref_max_v"],
        "source": result["source"],
    }


def line_metrics(result: LineRegResult) -> dict[str, Any]:
    """Extract scalar line regulation metrics."""
    return {
        "line_reg_v_per_v": result["line_reg_v_per_v"],
        "line_reg_ppm_per_v": result["line_reg_ppm_per_v"],
        "vref_at_vdd_nom_v": result["vref_at_vdd_nom_v"],
        "source": result["source"],
    }


def load_metrics(result: LoadRegResult) -> dict[str, Any]:
    """Extract scalar load regulation metrics."""
    return {
        "load_reg_v_per_a": result["load_reg_v_per_a"],
        "r_out_measured_ohm": result["r_out_measured_ohm"],
        "vref_no_load_v": result["vref_no_load_v"],
        "source": result["source"],
    }


def dropout_metrics(result: DropoutResult) -> dict[str, Any]:
    """Extract scalar smooth dropout metrics."""
    return {
        "vref_nominal_v": result["vref_nominal_v"],
        "vdd_dropout_v": result["vdd_dropout_v"],
        "dropout_v": result["dropout_v"],
        "source": result["source"],
    }


def psrr_metrics(result: PsrrSimulationResult) -> dict[str, Any]:
    """Extract scalar PSRR metrics."""
    return {
        "psrr_dc_db": result["psrr_dc_db"],
        "psrr_1khz_db": result["psrr_1khz_db"],
        "psrr_1mhz_db": result["psrr_1mhz_db"],
        "psrr_min_db": result["psrr_min_db"],
        "source": result["source"],
    }


def noise_metrics(result: NoiseSimulationResult) -> dict[str, Any]:
    """Extract scalar output noise metrics."""
    metrics: dict[str, Any] = {
        "en_1hz_v_per_sqrt_hz": result["en_1hz_v_per_sqrt_hz"],
        "en_white_v_per_sqrt_hz": result["en_white_v_per_sqrt_hz"],
        "flicker_corner_hz": result["flicker_corner_hz"],
        "integrated_noise_v": result["integrated_noise_v"],
        "source": result["source"],
    }
    breakdown = result.get("breakdown")
    if breakdown is not None:
        shares = breakdown["shares_white_pct"]
        metrics.update(
            {
                "noise_mode": "physical",
                "loop_bw_hz": breakdown["loop_bw_hz"],
                "r1_ohm": breakdown["r1_ohm"],
                "share_opamp_pct": shares["opamp"],
                "share_r1_pct": shares["r1"],
                "share_r_out_pct": shares["r_out"],
                "share_q1_q2_pct": shares["q1_q2"],
                "share_q3_pct": shares["q3"],
                "share_mirror_pct": shares["mirror"],
            }
        )
    return metrics


def startup_metrics(result: StartupResult) -> dict[str, Any]:
    """Extract scalar startup transient metrics."""
    return {
        "vref_target_v": result["vref_target_v"],
        "vref_final_v": result["vref_final_v"],
        "t_por_release_s": result["t_por_release_s"],
        "t_settle_s": result["t_settle_s"] if result["settled"] else None,
        "settled": result["settled"],
        "overshoot_v": result["overshoot_v"],
        "source": result["source"],
    }


def trim_metrics(result: TrimSweepResult) -> dict[str, Any]:
    """Extract scalar 7-bit R3out trim metrics."""
    return {
        "trim_bits": result["trim_bits"],
        "num_codes": result["num_codes"],
        "vref_code0_v": result["vref_code0_v"],
        "vref_center_v": result["vref_center_v"],
        "vref_code_max_v": result["vref_code_max_v"],
        "trim_span_v": result["trim_span_v"],
        "step_mean_mv": result["step_mean_mv"],
        "step_min_mv": result["step_min_mv"],
        "step_max_mv": result["step_max_mv"],
        "dnl_max_lsb": result["dnl_max_lsb"],
        "inl_max_lsb": result["inl_max_lsb"],
        "is_monotonic": result["is_monotonic"],
        "source": result["source"],
    }


def stability_metrics(result: StabilityResult) -> dict[str, Any]:
    """Extract scalar feedback loop stability metrics."""
    return {
        "loop_gain_dc_db": result["loop_gain_dc_db"],
        "ugf_hz": result["ugf_hz"],
        "phase_margin_deg": result["phase_margin_deg"],
        "f_180_hz": result["f_180_hz"],
        "gain_margin_db": result["gain_margin_db"],
        "is_stable": result["is_stable"],
        "sign_convention": result["sign_convention"],
        "source": result["source"],
    }


def mismatch_metrics(result: MismatchResult) -> dict[str, Any]:
    """Extract scalar Monte Carlo mismatch and trim qualification metrics."""
    return {
        "n_samples": result["n_samples"],
        "seed": result["seed"],
        "vref_target_v": result["vref_target_v"],
        "mean_untrimmed_v": result["mean_untrimmed_v"],
        "mean_trimmed_v": result["mean_trimmed_v"],
        "sigma_untrimmed_mv": result["sigma_untrimmed_mv"],
        "sigma_trimmed_mv": result["sigma_trimmed_mv"],
        "sigma_reduction_ratio": result["sigma_reduction_ratio"],
        "max_abs_err_untrimmed_mv": result["max_abs_err_untrimmed_mv"],
        "max_abs_err_trimmed_mv": result["max_abs_err_trimmed_mv"],
        "within_3mv_untrimmed": result["within_3mv_untrimmed"],
        "within_3mv_trimmed": result["within_3mv_trimmed"],
        "passes_sigma_gate": result["passes_sigma_gate"],
        "passes_window_gate": result["passes_window_gate"],
        "source": result["source"],
    }
