#!/bin/bash
#SBATCH -J prebuild-tvm-ffi-lux
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# ---------------------------------------------------------------------------
# One-time job that compiles the tvm-ffi torch<->DLPack ROCm addon for the Lux
# vLLM environment into external/tvm-ffi/lib, as
# deployments/frontier/setup/prebuild-tvm-ffi-frontier.sh does on Frontier.
# Without it, every vLLM server pays the JIT compile on first import, and a job
# killed mid-compile leaves a lock that hangs the next one.
#
# Submit after build-vllm-rocm72-lux.sh has finished:
#   PROJECT_ROOT=$PWD sbatch -A <allocation> deployments/lux/setup/prebuild-tvm-ffi-lux.sh
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
if [[ ! -f "${REPO}/pyproject.toml" ]]; then
    REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
fi
[[ -f "${REPO}/pyproject.toml" ]] || {
    echo "ERROR: submit from the repository root or export PROJECT_ROOT" >&2
    exit 2
}
VENV="${VLLM_VENV_PATH:-$REPO/.venv-vllm}"
source "${REPO}/deployments/frontier/setup/tvm-ffi-artifact.sh"
ARTIFACT_DIR="${TVM_FFI_ARTIFACT_DIR:-${REPO}/external/tvm-ffi/lib}"
mkdir -p "$ARTIFACT_DIR"

set +eu
source /sw/lux/init/profile
set -eu
module reset
module load rocm/7.2.4 gcc/14.4.0
source "$VENV/bin/activate"

# torch's cpp_extension.include_paths() demands CUDA_HOME, even for ROCm.
export CUDA_HOME=/opt/rocm-7.2.4
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
"$CXX" --version | head -1

# Stop tvm_ffi from starting its own build into ~/.cache at import time.
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export TVM_FFI_ARTIFACT_DIR="$ARTIFACT_DIR"
export TVM_FFI_CACHE_DIR="$ARTIFACT_DIR"
# torch 2.14 headers require C++20; tvm-ffi defaults to -std=c++17 and appends these flags after it.
export TVM_FFI_JIT_EXTRA_CFLAGS="-std=c++20"

echo "Hostname: $(hostname)"
python -c 'import torch; print("torch:", torch.__version__, "hip:", torch.version.hip)'
rm -f "$ARTIFACT_DIR"/*.lock "$HOME/.cache/tvm-ffi"/*.lock 2>/dev/null || true

TVM_LIB="$(tvm_ffi_artifact_name "$VENV")"
if [[ -s "$ARTIFACT_DIR/$TVM_LIB" ]]; then
    echo "$TVM_LIB already installed in $ARTIFACT_DIR"
    exit 0
fi

echo "[$(date)] Building $TVM_LIB into $ARTIFACT_DIR ..."
python -m tvm_ffi.utils._build_optional_torch_c_dlpack \
    --output-dir "$ARTIFACT_DIR" \
    --libname "$TVM_LIB" \
    --build-with-rocm

[[ -s "$ARTIFACT_DIR/$TVM_LIB" ]] || { echo "FAIL: $TVM_LIB not produced." >&2; exit 1; }
echo "OK: $ARTIFACT_DIR/$TVM_LIB"
