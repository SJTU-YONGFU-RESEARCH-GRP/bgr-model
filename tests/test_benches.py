"""CLI smoke tests for all 7 core bench scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


@pytest.mark.parametrize(
    ("script", "section", "stem"),
    [
        ("run_temp_sweep.py", "temp", "temp_sweep"),
        ("run_line_reg.py", "line", "line_reg"),
        ("run_load_reg.py", "load", "load_reg"),
        ("run_dropout.py", "dropout", "dropout_sweep"),
        ("run_psrr.py", "psrr", "psrr"),
        ("run_noise.py", "noise", "noise_spectrum"),
        ("run_startup.py", "startup", "startup_waveform"),
        ("run_trim.py", "trim", "trim_sweep"),
        ("run_stability.py", "stability", "stability_gain"),
        ("run_mismatch.py", "mismatch", "mismatch_hist"),
    ],
)
def test_bench_script_python(tmp_path: Path, script: str, section: str, stem: str) -> None:
    """Each of the 10 bench scripts runs cleanly on Python and emits CSV/SVG/JSON."""
    out = tmp_path / section
    cmd = [
        sys.executable,
        str(SCRIPTS / script),
        "--preset",
        "kuijk",
        "--simulator",
        "python",
        "--output-dir",
        str(out),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    csv_name = (
        "stability.csv"
        if section == "stability"
        else ("mismatch_mc.csv" if section == "mismatch" else f"{stem}.csv")
    )
    assert (out / csv_name).is_file()
    assert (out / f"{stem}.svg").is_file()
    metrics = json.loads((out / "bgr_metrics.json").read_text(encoding="utf-8"))
    assert section in metrics
    assert metrics[section]["source"] == "python"


def test_banba_preset_cli_and_trim_code(tmp_path: Path) -> None:
    """Banba 0.6 V preset and --trim-code flag propagate cleanly through CLI."""
    out_mid = tmp_path / "banba_64"
    out_hi = tmp_path / "banba_96"
    for out, code in ((out_mid, "64"), (out_hi, "96")):
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "run_temp_sweep.py"),
                "--preset",
                "banba",
                "--trim-code",
                code,
                "--simulator",
                "python",
                "--output-dir",
                str(out),
            ],
            cwd=ROOT,
            check=True,
        )
    m64 = json.loads((out_mid / "bgr_metrics.json").read_text(encoding="utf-8"))["temp"]
    m96 = json.loads((out_hi / "bgr_metrics.json").read_text(encoding="utf-8"))["temp"]
    assert m64["vref_at_t0_v"] == pytest.approx(0.60, abs=0.01)
    assert m96["vref_at_t0_v"] > m64["vref_at_t0_v"]
