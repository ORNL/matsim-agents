#!/bin/bash
#SBATCH -J materials-properties
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH -q debug
# ---------------------------------------------------------------------------
# matsim-agents: MLIP materials properties (EOS, phonons/QHA, surfaces, GSF, GB, alloy MC,
# MD diffusion) on one Frontier GPU with HydraGNN branch-7 (OMat24).
#
# Submit from the repository root (Slurm runs a spooled copy, so the repo path comes from
# PROJECT_ROOT):
#   PROJECT_ROOT=$PWD sbatch -A <account> deployments/frontier/jobs/job-materials-properties-frontier.sh
#
# Override at submit time:
#   PROJECT_ROOT=$PWD MATSIM_PROPERTIES_CONFIG=/path/to/config.yaml MATSIM_PROPERTIES_OUT=/path/to/out \
#     sbatch -A <account> deployments/frontier/jobs/job-materials-properties-frontier.sh
#
# The run resumes: resubmitting with the same output directory skips finished stages.
# ---------------------------------------------------------------------------

set -euo pipefail

# ── paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
[[ ! -f "${REPO}/pyproject.toml" ]] && REPO=${PROJECT_ROOT:?export PROJECT_ROOT}
PROJ="$(dirname "${REPO}")"
VENV=$REPO/.venv
source "$REPO/deployments/common/hydragnn-env.sh"
if [[ -z "${MATSIM_HYDRAGNN_LOGDIR:-}" ]]; then
  # Default model: BEST6 with its checkpoint pinned, so finished stages resume by model hash.
  export MATSIM_HYDRAGNN_LOGDIR=$HYDRAGNN_BEST6_LOGDIR
  export MATSIM_HYDRAGNN_CHECKPOINT=${MATSIM_HYDRAGNN_CHECKPOINT:-$HYDRAGNN_BEST6_CHECKPOINT}
fi
CONFIG=${MATSIM_PROPERTIES_CONFIG:-$REPO/examples/materials_properties/w_bcc_hydragnn.yaml}
export OUTPUT_DIR=${MATSIM_PROPERTIES_OUT:-$PROJ/runs/materials-properties/$(basename "$CONFIG" .yaml)}
mkdir -p "$OUTPUT_DIR"

# ── modules & conda env ──────────────────────────────────────────────────────
source /sw/frontier/miniforge3/23.11.0-0/etc/profile.d/conda.sh
source "$REPO/deployments/frontier/setup/frontier-module-stack.sh"
load_frontier_rocm72_modules
source activate "$VENV"

hydragnn_export_pythonpath
# The venv may hold an older non-editable matsim_agents; run this checkout's code.
export PYTHONPATH="$REPO/src:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_USER_DB_PATH=/tmp/miopen-$SLURM_JOB_ID
mkdir -p "$MIOPEN_USER_DB_PATH"
export PYTORCH_ROCM_ARCH=gfx90a
export ROCM_ARCH=gfx90a
TORCH_LIB=$VENV/lib/python3.11/site-packages/torch/lib
export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export XALT_EXECUTABLE_TRACKING=no

# ── diagnostics ──────────────────────────────────────────────────────────────
echo "=========================================="
echo "[Frontier materials-properties]"
echo "Date:        $(date)"
echo "Job ID:      ${SLURM_JOB_ID:-N/A}"
echo "Host:        $(hostname)"
echo "Repo:        $REPO"
echo "Config:      $CONFIG"
echo "Logdir:      $MATSIM_HYDRAGNN_LOGDIR"
echo "Output dir:  $OUTPUT_DIR"
echo "=========================================="

cd "$REPO"
srun -N 1 -n 1 -c 7 --gpus-per-task=1 --gpu-bind=closest \
  matsim-agents properties run "$CONFIG"

echo "[$(date)] Materials properties finished. Results in $OUTPUT_DIR"
