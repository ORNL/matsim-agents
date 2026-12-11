#!/usr/bin/env bash
# install-vllm-rocm72-lux.sh — prepare and submit the Lux vLLM ROCm build.
#
# Same recipe as deployments/frontier/setup/install-vllm-rocm72.sh, on Lux's
# ROCm 7.2.4 and MI355X (gfx950), with vLLM v0.35.0 instead of v0.20.0: v0.35.0
# serves the 2026 architectures (Muse Spark, DeepSeek V4.1, Kimi K3.1, GLM-5.3,
# Gemma 4) and targets the same ROCm torch 2.14.0. The ROCm 7.2 wheels (torch
# 2.14.0, torchvision 0.29.0, triton-rocm 3.8.0) are published for Python 3.13,
# the version of the Lux base environment.
#
# Prerequisite: deployments/lux/setup/install.sh has already built the
# matsim-agents/HydraGNN environment. This script does not rebuild it.
#
# Phase 1: Create an isolated vLLM environment with the matching ROCm Torch.
# Phase 2: Pre-download vLLM build dependencies and sources (Lux compute
#          nodes have no outbound network).
# Phase 3: Submit build-vllm-rocm72-lux.sh as a compute batch job.
#
# Usage (on a login node):
#   SLURM_ACCOUNT=<allocation> bash deployments/lux/setup/install-vllm-rocm72-lux.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
[[ ! -f "${REPO}/pyproject.toml" ]] && REPO=${PROJECT_ROOT:?export PROJECT_ROOT}
PROJ="$(dirname "${REPO}")"
BASE_VENV="${BASE_VENV:-$REPO/.venv}"
VENV="${VLLM_VENV_PATH:-$REPO/.venv-vllm}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:?export SLURM_ACCOUNT=<allocation>}"
VLLM_SRC="${VLLM_SRC:-${REPO}/external/vllm/src}"
# ROCm triton revision that vLLM v0.35.0's cmake/external_projects/triton_kernels.cmake pins.
TRITON_KERNELS_REF="${TRITON_KERNELS_REF:-3ef5021860f07f76820cce2e4c8e92d5e834bf39}"
TRITON_SRC="${TRITON_SRC:-${REPO}/external/triton-rocm/${TRITON_KERNELS_REF}}"
PROTECTED_REQS="${VENV}/vllm-rocm-protected-requirements.txt"
ROCM_DIR=/opt/rocm-7.2.4

[[ -x "${BASE_VENV}/bin/python" ]] || {
    echo "ERROR: HydraGNN/matsim environment not found: ${BASE_VENV}" >&2
    echo "Run first: bash ${REPO}/deployments/lux/setup/install.sh" >&2
    exit 1
}
[[ -d "${ROCM_DIR}/share/amd_smi" ]] || { echo "ERROR: ${ROCM_DIR} not found: run on Lux" >&2; exit 1; }
if [[ ! -x "${VENV}/bin/python" ]]; then
    echo "Creating isolated vLLM environment: ${VENV}"
    "${BASE_VENV}/bin/python" -m venv "${VENV}"
fi

echo "=== Phase 1: Install ROCm Torch into isolated vLLM environment ==="
source "${VENV}/bin/activate"
pip install --index-url https://download.pytorch.org/whl/rocm7.2 \
    --extra-index-url https://pypi.org/simple \
    "torch==2.14.0" "torchvision==0.29.0"
python - <<'PY'
import torch

assert torch.__version__.startswith("2.14.0+rocm7.2"), torch.__version__
assert torch.version.hip and torch.version.hip.startswith("7.2"), torch.version.hip
print("isolated ROCm Torch verified", torch.__version__, torch.version.hip)
PY

echo "=== Phase 2: Pre-install vLLM build dependencies ==="
pip install --upgrade \
    "setuptools==79.0.1" \
    "grpcio==1.78.0" \
    "grpcio-reflection==1.78.0"
pip install \
    "cmake>=3.26.1,<4" \
    ninja \
    "packaging>=24.2" \
    pybind11 \
    setuptools-scm \
    wheel \
    "jinja2>=3.1.6"

VLLM_REF="${VLLM_REF:-v0.35.0}"
if [[ ! -d "$VLLM_SRC/.git" ]]; then
    echo "Cloning vLLM $VLLM_REF -> $VLLM_SRC"
    mkdir -p "$(dirname "$VLLM_SRC")"
    git clone --depth=1 --branch "$VLLM_REF" \
        https://github.com/vllm-project/vllm.git "$VLLM_SRC"
else
    want="$(git -C "$VLLM_SRC" rev-parse -q --verify "${VLLM_REF}^{commit}" \
        || { git -C "$VLLM_SRC" fetch -q --depth=1 origin "$VLLM_REF" && git -C "$VLLM_SRC" rev-parse FETCH_HEAD; })"
    have="$(git -C "$VLLM_SRC" rev-parse HEAD)"
    [[ "$have" == "$want" ]] || {
        echo "ERROR: $VLLM_SRC is at ${have:0:12}, not $VLLM_REF (${want:0:12}); remove it or set VLLM_SRC" >&2
        exit 1
    }
    echo "vLLM source already at $VLLM_SRC ($VLLM_REF)"
fi

# numpy and Triton are excluded: the ROCm builds use the pinned replacements below.
# mooncake-transfer-engine-rocm (disaggregated KV transfer only) has no published wheel.
echo "Installing vLLM ROCm requirements (numpy + triton + mooncake excluded)..."
grep -viE '^[[:space:]]*(numpy|triton|mooncake-transfer-engine-rocm)([<>=!~[:space:]].*)?$|^[[:space:]]*-r[[:space:]]' "$VLLM_SRC/requirements/rocm.txt" > "$PROTECTED_REQS"
grep -viE '^[[:space:]]*(numpy|triton)([<>=!~[:space:]].*)?$' "$VLLM_SRC/requirements/common.txt" >> "$PROTECTED_REQS"
printf 'torch==2.14.0+rocm7.2\ntorchvision==0.29.0+rocm7.2\n' > "${VENV}/vllm-torch-constraint.txt"
pip install -c "${VENV}/vllm-torch-constraint.txt" \
    --extra-index-url https://download.pytorch.org/whl/rocm7.2 -r "$PROTECTED_REQS"

# vLLM detects ROCm GPUs through amdsmi; the ROCm source tree is read-only.
echo "Installing amdsmi from ROCm 7.2.4..."
(
    amd_smi_build_dir="$(mktemp -d /tmp/amd_smi_build.XXXXXX)"
    trap 'rm -rf -- "$amd_smi_build_dir"' EXIT
    cp -r "${ROCM_DIR}/share/amd_smi" "$amd_smi_build_dir/amd_smi"
    pip install "$amd_smi_build_dir/amd_smi" --no-deps
)

# build-vllm-rocm72-lux.sh sets TRITON_KERNELS_SRC_DIR so cmake does not fetch it.
if [[ ! -d "$TRITON_SRC/python/triton_kernels/triton_kernels" ]]; then
    echo "Fetching ROCm triton ${TRITON_KERNELS_REF} -> $TRITON_SRC"
    mkdir -p "$TRITON_SRC"
    curl -fsSL "https://codeload.github.com/ROCm/triton/tar.gz/${TRITON_KERNELS_REF}" \
        | tar -xz --strip-components=1 -C "$TRITON_SRC"
else
    echo "triton_kernels source already at $TRITON_SRC"
fi

echo "Pinning numpy and triton-rocm..."
pip uninstall -y triton || true
pip install --no-deps --force-reinstall numpy==2.4.6
pip install --no-deps --force-reinstall \
    --extra-index-url https://download.pytorch.org/whl/rocm7.2 triton-rocm==3.8.0
python - <<'PY'
import importlib.metadata as md
import numpy

installed = {dist.metadata['Name'].lower(): dist.version for dist in md.distributions()}
print("numpy", numpy.__version__)
print("triton", installed.get("triton", "missing"))
print("triton-rocm", installed.get("triton-rocm", "missing"))
assert numpy.__version__ == "2.4.6",          f"numpy={numpy.__version__}"
assert installed.get("triton") in (None, "missing"), f"triton={installed.get('triton')}"
assert installed.get("triton-rocm") == "3.8.0",    f"triton-rocm={installed.get('triton-rocm')}"
print("All package version assertions passed.")
PY

# Ray versions from the Frontier recipe; --no-deps keeps torch pinned.
echo "=== Installing Ray 2.55.1 and dependencies (pinned, --no-deps) ==="
pip install --no-deps \
    "ray==2.55.1" \
    "msgpack==1.1.2" \
    "aiohttp_cors==0.8.1" \
    "colorful==0.5.8" \
    "smart_open==7.6.0" \
    "opencensus==0.11.4" \
    "opencensus-context==0.1.3" \
    "opentelemetry-exporter-prometheus==0.62b1" \
    "py-spy==0.4.2" \
    "python-discovery==1.3.0" \
    "virtualenv==21.3.1" \
    "distlib==0.4.0" \
    "wrapt==2.1.2" \
    "platformdirs==4.5.1"

python -c "import torch; print('isolated vLLM environment ready', torch.__version__, torch.version.hip)"

echo "=== Phase 3: Submitting vLLM build job ==="
# sbatch spools the script, so BASH_SOURCE-based REPO detection fails on the compute node.
export PROJECT_ROOT="$REPO"
export VLLM_VENV_PATH="$VENV"
mkdir -p "$PROJ/runs"
sbatch -A "$SLURM_ACCOUNT" --chdir="$PROJ/runs" --export=ALL,PROJECT_ROOT,VLLM_VENV_PATH \
    "$REPO/deployments/lux/setup/build-vllm-rocm72-lux.sh"
echo "Done. Monitor with: tail -f $PROJ/runs/build-vllm-rocm72-lux-<jobid>.out"
