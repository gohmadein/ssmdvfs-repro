#!/usr/bin/env bash
# Environment setup helper for Linux / WSL2 GPU servers with GPGPU-Sim + GPUWattch.
# Adapt CUDA_INSTALL_PATH and GPGPUSIM_ROOT to match your cluster environment.

set -euo pipefail

export CUDA_INSTALL_PATH="${CUDA_INSTALL_PATH:-/usr/local/cuda}"
export GPGPUSIM_ROOT="${GPGPUSIM_ROOT:-$HOME/gpgpu-sim_distribution}"
export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/4] Creating Python virtual environment..."
python3 -m venv "${REPO_ROOT}/.venv"
source "${REPO_ROOT}/.venv/bin/activate"
pip install --upgrade pip
pip install -r "${REPO_ROOT}/requirements.txt"
pip install -e "${REPO_ROOT}"

echo "[2/4] Checking GPGPU-Sim installation..."
if [ ! -d "${GPGPUSIM_ROOT}" ]; then
    echo "GPGPU-Sim not found at ${GPGPUSIM_ROOT}."
    echo "Clone it via: git clone https://github.com/gpgpu-sim/gpgpu-sim_distribution.git ${GPGPUSIM_ROOT}"
    echo "Then follow ADAPTATION_GUIDE.md to copy simulator/include/*.hpp and apply the 4 hook sites."
    exit 0
fi

echo "[3/4] Copying SSMDVFS C++17 headers into GPGPU-Sim source tree..."
mkdir -p "${GPGPUSIM_ROOT}/src/gpgpu-sim/ssmdvfs"
cp "${REPO_ROOT}/simulator/include/ssmdvfs_engine.hpp" "${GPGPUSIM_ROOT}/src/gpgpu-sim/ssmdvfs/"
cp "${REPO_ROOT}/simulator/include/baselines_cpp.hpp" "${GPGPUSIM_ROOT}/src/gpgpu-sim/ssmdvfs/"
cp "${REPO_ROOT}/simulator/gpgpusim_hooks/dvfs_hook_glue.hpp" "${GPGPUSIM_ROOT}/src/gpgpu-sim/ssmdvfs/"

echo "[4/4] Verify standalone C++17 unit test..."
g++ -std=c++17 -O2 -I"${REPO_ROOT}/simulator/include" -I"${REPO_ROOT}/simulator/gpgpusim_hooks" \
    "${REPO_ROOT}/simulator/src/test_engine.cpp" -o /tmp/test_ssmdvfs_engine
/tmp/test_ssmdvfs_engine
echo "Setup check finished. Next: follow ADAPTATION_GUIDE.md to patch and build GPGPU-Sim."
