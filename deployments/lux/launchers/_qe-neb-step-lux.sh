#!/bin/bash
# =============================================================================
# _qe-neb-step-lux.sh
#
# Launcher prefix for ONE Quantum ESPRESSO neb.x run on Lux (AMD MI355X, gfx950).
# QENebConfig.launcher is a prefix; the Python side appends the executable and its arguments:
#
#   bash _qe-neb-step-lux.sh <ranks> <threads_per_rank> <neb_bin> [neb.x args...]
#
# Run inside a Slurm allocation, from the directory neb.x should run in. One srun step on one node.
# Parallelise over NEB images with neb.x -ni (see docs/quantum-espresso-lux.md); GPU-aware MPI is off.
# Environment: MATSIM_DEVICES_PER_NODE (placement; falls back to MATSIM_GPUS_PER_NODE, default 8), MATSIM_DEVICE_MASK, MATSIM_NODE_DEVICES,
# MATSIM_ASSIGNED_NODES, MATSIM_QE_GPU_TELEMETRY_DIR. Module overrides: see _lux-qe-env.sh.
# =============================================================================

set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 <ranks> <threads_per_rank> <neb_bin> <neb.x args...>" >&2
  exit 2
fi

RANKS="$1"
THREADS_PER_RANK="$2"
NEB_BIN="$3"
shift 3

[[ -x "${NEB_BIN}" ]] || { echo "neb.x not executable: ${NEB_BIN}" >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_lux-qe-env.sh"

export OMP_NUM_THREADS="${THREADS_PER_RANK}"

echo "[qe-neb-step] $(date) host=$(hostname) cwd=$(pwd) ranks=${RANKS} threads=${THREADS_PER_RANK}"
NODE_ARGS=()
if [[ -n "${MATSIM_ASSIGNED_NODES:-}" ]]; then
  NODE_ARGS=(--nodelist "${MATSIM_ASSIGNED_NODES}")
fi
STEP_GPUS="${MATSIM_DEVICES_PER_NODE:-${MATSIM_GPUS_PER_NODE:-8}}"
GPU_ARGS=(--gpus-per-node="${STEP_GPUS}" --gpu-bind=closest)
STEP_ENV=()
STEP_SHARE=(--exclusive)
if [[ -n "${MATSIM_DEVICE_MASK:-}" && -n "${MATSIM_NODE_DEVICES:-}" \
      && "${STEP_GPUS}" != "${MATSIM_NODE_DEVICES}" ]]; then
  GPU_ARGS=(--gpus-per-node="${MATSIM_NODE_DEVICES}" --gpu-bind=none)
  STEP_SHARE=(--overlap)
  STEP_ENV=(env -u HIP_VISIBLE_DEVICES "ROCR_VISIBLE_DEVICES=${MATSIM_DEVICE_MASK}")
fi
echo "[qe-neb-step] assigned_nodes=${MATSIM_ASSIGNED_NODES:-scheduler-selected}" \
  "placed_devices=${MATSIM_DEVICE_MASK:-all}"
echo "[qe-neb-step] srun ${STEP_SHARE[*]} -N 1 -n ${RANKS} ${GPU_ARGS[*]} ${NEB_BIN} $*"
RUNNER=(srun \
  "${STEP_SHARE[@]}" \
  "${NODE_ARGS[@]}" \
  -N 1 \
  -n "${RANKS}" \
  -c "${THREADS_PER_RANK}" \
  "${GPU_ARGS[@]}" \
  "${STEP_ENV[@]}" \
  "${NEB_BIN}" "$@")
if [[ -n "${MATSIM_QE_GPU_TELEMETRY_DIR:-}" ]]; then
  source "${SCRIPT_DIR}/../../common/qe_gpu_telemetry.sh"
  telemetry_log="${MATSIM_QE_GPU_TELEMETRY_DIR}/neb-${SLURM_JOB_ID:-local}-${BASHPID}.log"
  qe_gpu_telemetry_exec lux "${telemetry_log}" "${RUNNER[@]}"
else
  "${RUNNER[@]}"
fi
