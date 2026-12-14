#!/bin/bash
# =============================================================================
# _qe-step-perlmutter.sh
#
# Inner-step launcher for ONE Quantum ESPRESSO pw.x single-point on NERSC
# Perlmutter (NVIDIA A100 / sm_80). Called by the active-learning Python driver
# (matsim_agents.backends.dft.qe.QEBackend) via:
#
#   bash _qe-step-perlmutter.sh <work_dir> <pw_bin> <input_file> \
#                               <nodes> <ranks_per_node> <threads_per_rank>
#
# This mirrors _vasp-step-perlmutter.sh / _qe-step-frontier.sh: it performs the
# full module swap to the QE build's toolchain so the driver shell (PrgEnv-gnu
# + fairchem/HydraGNN venv) never has to, and it is safe to invoke concurrently
# from multiple Python threads in one allocation (each call issues its own
# `srun --exclusive` step).
#
# Toolchain pin matches deployments/perlmutter/setup/build-qe-gpu-perlmutter.sh and
# deployments/perlmutter/launchers/run-pw-gpu-perlmutter.sh:
#   PrgEnv-nvidia + NVHPC 25.5 (CUDA 12.9) + cray-mpich + cray-fftw.
# =============================================================================

set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 <work_dir> <pw_bin> <input_file> <nodes> <ranks_per_node> <threads_per_rank>" >&2
  exit 2
fi

WORK_DIR="$1"
PW_BIN="$2"
INPUT="$3"
NNODES="$4"
RANKS_PER_NODE="$5"
THREADS_PER_RANK="$6"
TOTAL_RANKS=$(( NNODES * RANKS_PER_NODE ))
# Devices per node come from the placement; several ranks may share one device.
GPUS_PER_NODE="${MATSIM_DEVICES_PER_NODE:-$RANKS_PER_NODE}"

[[ -d "${WORK_DIR}" ]] || { echo "work_dir not a directory: ${WORK_DIR}" >&2; exit 2; }
[[ -x "${PW_BIN}"   ]] || { echo "pw.x not executable: ${PW_BIN}" >&2; exit 2; }
[[ -f "${INPUT}"    ]] || { echo "input file missing: ${INPUT}" >&2; exit 2; }

# ── Module swap to the QE build's toolchain ──────────────────────────────────
# Resolve the repo so we can reuse the shared module-stack helpers. The
# active-learning driver passes absolute paths, so derive REPO from this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
[[ ! -f "${REPO}/pyproject.toml" ]] && \
  REPO=${PROJECT_ROOT:?export PROJECT_ROOT}

# shellcheck disable=SC1091
source "${REPO}/deployments/perlmutter/setup/perlmutter-module-stack.sh"
load_perlmutter_modules_nvidia
module load cray-fftw || echo "WARNING: cray-fftw not loaded"

export CUDA_HOME="${CUDA_HOME:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/math_libs/12.9/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"

# Strip env vars set by the Python venv that would perturb the QE launch.
unset LD_PRELOAD  || true
unset PYTHONPATH  || true

# ── QE runtime tuning ────────────────────────────────────────────────────────
export OMP_NUM_THREADS="${THREADS_PER_RANK}"
export OMP_PLACES="cores"
export OMP_PROC_BIND="close"
# GPU-aware MPI (GTL) is off by default: the GTL library is not linked in the
# benchmark environment and forcing it triggers init aborts. Opt in explicitly
# via MATSIM_QE_ENABLE_GPU_AWARE_MPI=1 only when GTL-linked MPICH is guaranteed.
if [[ "${MATSIM_QE_ENABLE_GPU_AWARE_MPI:-0}" == "1" ]]; then
  export MPICH_GPU_SUPPORT_ENABLED=1
else
  export MPICH_GPU_SUPPORT_ENABLED=0
fi

cd "${WORK_DIR}"

echo "[qe-step] $(date) host=$(hostname) work_dir=${WORK_DIR}"
NODE_ARGS=()
if [[ -n "${MATSIM_ASSIGNED_NODES:-}" ]]; then
  NODE_ARGS=(--nodelist "${MATSIM_ASSIGNED_NODES}")
fi
echo "[qe-step] assigned_nodes=${MATSIM_ASSIGNED_NODES:-scheduler-selected}"

# --exclusive lets the AL driver run several of these srun steps concurrently
# inside one allocation (as with _vasp-step-perlmutter.sh); without it Slurm
# serialises the steps ("Job step creation temporarily disabled").
# Slurm picks which GPUs a step receives, so a GPU count alone cannot honour the
# placement's device indices. When the placement uses only some of the node's
# GPUs, take them all for the step and expose only the placed ones inside it.
STEP_GPUS="${GPUS_PER_NODE}"
GPU_ARGS=(--gpus-per-node="${STEP_GPUS}" --gpu-bind=closest)
STEP_ENV=()
STEP_SHARE=(--exclusive)
if [[ -n "${MATSIM_DEVICE_MASK:-}" && -n "${MATSIM_NODE_DEVICES:-}" \
      && "${STEP_GPUS}" != "${MATSIM_NODE_DEVICES}" ]]; then
  GPU_ARGS=(--gpus-per-node="${MATSIM_NODE_DEVICES}" --gpu-bind=none)
  # Other pools may hold the node's remaining GPUs (e.g. a vLLM step); the
  # placement keeps devices disjoint, so overlap instead of waiting for them.
  STEP_SHARE=(--overlap)
  STEP_ENV=(env "CUDA_VISIBLE_DEVICES=${MATSIM_DEVICE_MASK}")
fi
POOL_ARGS=()
if [[ -n "${QE_NPOOL:-}" ]]; then POOL_ARGS=(-nk "${QE_NPOOL}"); fi
echo "[qe-step] srun ${STEP_SHARE[*]} -N ${NNODES} -n ${TOTAL_RANKS} -c ${THREADS_PER_RANK}" \
  "${GPU_ARGS[*]} ${STEP_ENV[*]} ${PW_BIN} -in ${INPUT} ${POOL_ARGS[*]}"
echo "[step] gpu_args=${GPU_ARGS[*]} placed_devices=${MATSIM_DEVICE_MASK:-all}"
RUNNER=(srun \
  "${STEP_SHARE[@]}" \
  "${NODE_ARGS[@]}" \
  -N "${NNODES}" \
  -n "${TOTAL_RANKS}" \
  -c "${THREADS_PER_RANK}" \
  "${GPU_ARGS[@]}" \
  "${STEP_ENV[@]}" \
  "${PW_BIN}" -in "${INPUT}" "${POOL_ARGS[@]}")
if [[ -n "${MATSIM_QE_GPU_TELEMETRY_DIR:-}" ]]; then
  source "${REPO}/deployments/common/qe_gpu_telemetry.sh"
  telemetry_log="${MATSIM_QE_GPU_TELEMETRY_DIR}/pw-${SLURM_JOB_ID:-local}-${BASHPID}.log"
  qe_gpu_telemetry_exec perlmutter "${telemetry_log}" "${RUNNER[@]}"
else
  "${RUNNER[@]}"
fi
