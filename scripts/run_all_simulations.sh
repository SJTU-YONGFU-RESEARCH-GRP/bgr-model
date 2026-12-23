#!/usr/bin/env bash
# Run all 10 bgr-model benches for python, ngspice, and spectre engines.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs}"
PRESET="kuijk"
SKIP_MISSING=0

BENCH_SCRIPTS=(
    run_temp_sweep.py
    run_line_reg.py
    run_load_reg.py
    run_dropout.py
    run_psrr.py
    run_noise.py
    run_startup.py
    run_trim.py
    run_stability.py
    run_mismatch.py
)

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run all 10 bandgap reference benches across python, ngspice, and spectre:
  \${OUTPUT_ROOT}/{python,ngspice,spectre}/

Options:
  --output-root DIR   Base output directory (default: ${ROOT_DIR}/outputs).
  --preset NAME       Topology preset: kuijk, banba, brokaw, or all (default: kuijk).
  --skip-missing      Skip ngspice/spectre when binaries are absent.
  -h, --help          Show this message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
        --preset) PRESET="$2"; shift 2 ;;
        --skip-missing) SKIP_MISSING=1; shift ;;
        -h | --help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

cd "${ROOT_DIR}"

if [[ -z "${LM_LICENSE_FILE:-}" && -f /eda/cadence/license.dat ]]; then
    export LM_LICENSE_FILE=/eda/cadence/license.dat
    export CDS_LIC_FILE=/eda/cadence/license.dat
fi

export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON:-}" ]]; then
    :
elif [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    PYTHON="${ROOT_DIR}/.venv/bin/python"
else
    COMMON_GIT_DIR="$(git rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "${COMMON_GIT_DIR}" && -x "$(dirname "${COMMON_GIT_DIR}")/.venv/bin/python" ]]; then
        PYTHON="$(dirname "${COMMON_GIT_DIR}")/.venv/bin/python"
    else
        PYTHON="python3"
    fi
fi

run_engine() {
    local preset="$1"
    local engine="$2"
    local out_root="$3"
    local out="${out_root}/${engine}"

    if [[ "${engine}" != "python" && "${SKIP_MISSING}" -eq 1 ]]; then
        if [[ "${engine}" == "ngspice" ]] && ! command -v ngspice >/dev/null 2>&1; then
            echo "Skipping ngspice — not on PATH."
            return 2
        fi
        if [[ "${engine}" == "spectre" ]] && ! command -v spectre >/dev/null 2>&1 \
            && [[ ! -x /eda/cadence/SPECTRE241/tools/bin/spectre ]]; then
            echo "Skipping spectre — not on PATH."
            return 2
        fi
    fi

    echo "=== Engine: ${engine} (preset=${preset}) ==="
    for script in "${BENCH_SCRIPTS[@]}"; do
        "${PYTHON}" "scripts/${script}" --preset "${preset}" --simulator "${engine}" --output-dir "${out}"
    done
    "${PYTHON}" scripts/write_engine_report.py --output-dir "${out}" --simulator "${engine}" --output-root "${out_root}"
    return 0
}

run_preset() {
    local preset="$1"
    local out_root="$2"
    mkdir -p "${out_root}"
    local ran_engines=()
    for engine in python ngspice spectre; do
        set +e
        run_engine "${preset}" "${engine}" "${out_root}"
        local rc=$?
        set -e
        if [[ "${rc}" -eq 0 ]]; then
            ran_engines+=("${engine}")
        elif [[ "${rc}" -ne 2 ]]; then
            return "${rc}"
        fi
    done
    if [[ "${#ran_engines[@]}" -ge 2 ]]; then
        echo "=== Engine comparison (preset=${preset}, engines=${ran_engines[*]}) ==="
        "${PYTHON}" scripts/compare_engines.py --output-root "${out_root}" --engines "${ran_engines[@]}" --check-parity
    else
        echo "=== Skipping cross-engine comparison (only ${ran_engines[*]} ran) ==="
    fi
    "${PYTHON}" scripts/plot_overlay.py --output-root "${out_root}" --engines "${ran_engines[@]}"
    echo "Done (${preset}). See ${out_root}/REPORT.md and ${out_root}/COMPARE_REPORT.md"
}

if [[ "${PRESET}" == "all" ]]; then
    for p in kuijk banba brokaw; do
        run_preset "${p}" "${OUTPUT_ROOT}/${p}"
    done
else
    run_preset "${PRESET}" "${OUTPUT_ROOT}"
fi
