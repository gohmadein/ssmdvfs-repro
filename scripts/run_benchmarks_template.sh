#!/usr/bin/env bash
# Template script to execute Fig. 4 benchmarks on a patched GPGPU-Sim + GPUWattch setup.
# Usage:
#   BENCHMARK_BIN_DIR=/path/to/bins GPGPUSIM_ROOT=/path/to/gpgpu-sim bash scripts/run_benchmarks_template.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK_BIN_DIR="${BENCHMARK_BIN_DIR:-/data/benchmarks/bin}"
GPGPUSIM_ROOT="${GPGPUSIM_ROOT:-$HOME/gpgpu-sim_distribution}"
OUT_DIR="${REPO_ROOT}/outputs/gpgpusim_real"

source "${GPGPUSIM_ROOT}/setup_environment"
source "${REPO_ROOT}/.venv/bin/activate"

python "${REPO_ROOT}/scripts/run_full_pipeline.py" \
    --mode gpgpusim \
    --benchmark-bin-dir "${BENCHMARK_BIN_DIR}" \
    --gpgpusim-config "${REPO_ROOT}/simulator/gpgpusim_hooks/titanx_dvfs.config" \
    --output-root "${OUT_DIR}"
