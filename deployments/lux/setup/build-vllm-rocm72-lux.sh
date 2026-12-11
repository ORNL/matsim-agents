#!/bin/bash
#SBATCH -J build-vllm-rocm72-lux
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 03:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#
# Compute-node job: build vLLM from source against ROCm 7.2.4 for MI355X (gfx950).
#
# Prerequisites (done on the login node by install-vllm-rocm72-lux.sh):
#   - Isolated vLLM ROCm 7.2 venv already exists at $VENV
#   - vLLM and triton sources already cloned at $VLLM_SRC and $TRITON_SRC
#   - vLLM ROCm build deps already pip-installed into the venv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
[[ ! -f "${REPO}/pyproject.toml" ]] && REPO=${PROJECT_ROOT:?export PROJECT_ROOT}
VENV="${VLLM_VENV_PATH:-$REPO/.venv-vllm}"
VLLM_SRC="${VLLM_SRC:-${REPO}/external/vllm/src}"
TRITON_KERNELS_REF="${TRITON_KERNELS_REF:-3ef5021860f07f76820cce2e4c8e92d5e834bf39}"
TRITON_SRC="${TRITON_SRC:-${REPO}/external/triton-rocm/${TRITON_KERNELS_REF}}"
ROCM_DIR=/opt/rocm-7.2.4

set +eu
source /sw/lux/init/profile
set -eu
module reset
module load rocm/7.2.4 gcc/14.4.0
source "$VENV/bin/activate"

[[ -d "$VLLM_SRC/.git" ]] || { echo "ERROR: vLLM source not found at $VLLM_SRC"; exit 1; }
[[ -d "$TRITON_SRC/python/triton_kernels/triton_kernels" ]] \
    || { echo "ERROR: triton_kernels source not found under $TRITON_SRC"; exit 1; }

# This torch build's headers use C++20 `requires` clauses; older vLLM tags hardcode C++17.
sed -i 's/set(CMAKE_CXX_STANDARD 17)/set(CMAKE_CXX_STANDARD 20)/' "$VLLM_SRC/CMakeLists.txt"

echo "=== Building vLLM from source (ROCm 7.2.4, gfx950) ==="
echo "Source: $VLLM_SRC  ($(cd "$VLLM_SRC" && git describe --tags --always))"
echo "venv:   $VENV"
echo "Node:   $(hostname)"

export PYTORCH_ROCM_ARCH=gfx950
export ROCM_HOME="$ROCM_DIR"
export HIP_HOME="$ROCM_DIR"
export CMAKE_PREFIX_PATH="${ROCM_DIR}:${CMAKE_PREFIX_PATH:-}"
# torch's LoadHIP.cmake sets hip_FOUND but not the legacy HIP_FOUND that vLLM's CMakeLists.txt checks.
export CMAKE_ARGS="-DHIP_FOUND=ON${CMAKE_ARGS:+ ${CMAKE_ARGS}}"
# The system g++ (GCC 11) is too old for these torch headers; gcc/14.4.0 is the module compiler.
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
"$CXX" --version | head -1
export MAX_JOBS="${MAX_JOBS:-64}"
export TRITON_KERNELS_SRC_DIR="${TRITON_SRC}/python/triton_kernels/triton_kernels"
export VLLM_TARGET_DEVICE=rocm

cd "$VLLM_SRC"
pip install --no-deps --no-build-isolation . --verbose

python -c "import vllm; print('vllm.__version__ =', vllm.__version__)"
echo "=== vLLM build complete ==="
