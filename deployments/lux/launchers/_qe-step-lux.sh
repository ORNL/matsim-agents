#!/bin/bash
# =============================================================================
# _qe-step-lux.sh
#
# Inner-step launcher for ONE Quantum ESPRESSO pw.x single-point on Lux (AMD MI355X, gfx950).
# Same interface as _qe-step-frontier.sh, so a campaign config can point pw_wrapper at it:
#
#   bash _qe-step-lux.sh <work_dir> <pw_bin> <input_file> <nodes> <ranks_per_node> <threads_per_rank>
#
# Run inside a Slurm allocation; each call issues its own srun step, so several can run concurrently.
# Environment: MATSIM_DEVICES_PER_NODE, MATSIM_DEVICE_MASK, MATSIM_NODE_DEVICES, MATSIM_ASSIGNED_NODES
# (set by the resource placement), QE_NPOOL (k-point pools, pw.x -nk; unset: QE default),
# MATSIM_QE_GPU_TELEMETRY_DIR (sample rocm-smi during the step). Module overrides: see _lux-qe-env.sh.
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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
export REPO
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_lux-qe-env.sh"

export OMP_NUM_THREADS="${THREADS_PER_RANK}"

cd "${WORK_DIR}"

echo "[qe-step] $(date) host=$(hostname) work_dir=${WORK_DIR}"
NODE_ARGS=()
if [[ -n "${MATSIM_ASSIGNED_NODES:-}" ]]; then
  NODE_ARGS=(--nodelist "${MATSIM_ASSIGNED_NODES}")
fi
echo "[qe-step] assigned_nodes=${MATSIM_ASSIGNED_NODES:-scheduler-selected}"
INPUT_NAME="$(basename "${INPUT}")"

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
  # With the mask alone every rank sees the same devices and pw.x uses the first; give each
  # rank on a node its own placed device (round-robin when ranks share devices).
  STEP_ENV=(env -u HIP_VISIBLE_DEVICES "MATSIM_DEVICE_MASK=${MATSIM_DEVICE_MASK}" bash -c \
    'IFS=, read -ra d <<< "${MATSIM_DEVICE_MASK}"; export ROCR_VISIBLE_DEVICES="${d[SLURM_LOCALID % ${#d[@]}]}"; exec "$@"' _)
fi
POOL_ARGS=()
if [[ -n "${QE_NPOOL:-}" ]]; then POOL_ARGS=(-nk "${QE_NPOOL}"); fi
echo "[qe-step] srun ${STEP_SHARE[*]} -N ${NNODES} -n ${TOTAL_RANKS} -c ${THREADS_PER_RANK}" \
  "${GPU_ARGS[*]} ${STEP_ENV[*]} ${PW_BIN} -in ${INPUT_NAME} ${POOL_ARGS[*]}"
echo "[step] gpu_args=${GPU_ARGS[*]} placed_devices=${MATSIM_DEVICE_MASK:-all}"
RUNNER=(srun \
  "${STEP_SHARE[@]}" \
  "${NODE_ARGS[@]}" \
  -N "${NNODES}" \
  -n "${TOTAL_RANKS}" \
  -c "${THREADS_PER_RANK}" \
  "${GPU_ARGS[@]}" \
  "${STEP_ENV[@]}" \
  "${PW_BIN}" -in "${INPUT_NAME}" "${POOL_ARGS[@]}")
if [[ -n "${MATSIM_QE_GPU_TELEMETRY_DIR:-}" ]]; then
  source "${REPO}/deployments/common/qe_gpu_telemetry.sh"
  telemetry_log="${MATSIM_QE_GPU_TELEMETRY_DIR}/pw-${SLURM_JOB_ID:-local}-${BASHPID}.log"
  qe_gpu_telemetry_exec lux "${telemetry_log}" "${RUNNER[@]}"
else
  "${RUNNER[@]}"
fi
