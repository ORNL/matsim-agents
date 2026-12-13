#!/bin/bash
# One exclusive logical QE labeling step inside an Aurora PBS allocation.
# Contract: <work_dir> <pw_bin> <input_file> <nodes> <ranks_per_node> <threads_per_rank>
set -euo pipefail

[[ $# -eq 6 ]] || { echo "Usage: $0 <work_dir> <pw_bin> <input> <nodes> <ranks_per_node> <threads_per_rank>" >&2; exit 2; }
WORK_DIR=$1; PW_BIN=$2; INPUT=$3; NNODES=$4; RANKS_PER_NODE=$5; THREADS_PER_RANK=$6
TOTAL_RANKS=$((NNODES * RANKS_PER_NODE))
HOSTS=${MATSIM_ASSIGNED_NODES:?dispatcher must assign disjoint Aurora nodes}

export OMP_NUM_THREADS=${THREADS_PER_RANK}
export MPICH_GPU_SUPPORT_ENABLED=1
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}
cd "${WORK_DIR}"
echo "[qe-step] assigned_nodes=${HOSTS} ranks=${TOTAL_RANKS} ppn=${RANKS_PER_NODE}"
# Each rank owns THREADS_PER_RANK cores (--cpu-bind=cores would put all of a
# rank's OpenMP threads on one core).
CPU_ARGS=(--depth="${THREADS_PER_RANK}" --cpu-bind=depth)
# PALS mpiexec 1.8 has no "closest" keyword; default to the node's 12 FLAT tiles.
IFS=, read -r -a TILES <<<"${MATSIM_DEVICE_MASK:-0,1,2,3,4,5,6,7,8,9,10,11}"
RANK_TILES=()
for ((rank = 0; rank < RANKS_PER_NODE; rank++)); do
  RANK_TILES+=("${TILES[rank % ${#TILES[@]}]}")
done
GPU_ARGS=(--gpu-bind="list:$(IFS=:; echo "${RANK_TILES[*]}")")
# mpiexec sets each rank's ZE_AFFINITY_MASK from --gpu-bind (FLAT tile indices).
unset ZE_AFFINITY_MASK
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
# QE_NPOOL (optional): k-point pools, passed as pw.x -nk. Unset: QE default (one pool).
POOL_ARGS=()
if [[ -n "${QE_NPOOL:-}" ]]; then POOL_ARGS=(-nk "${QE_NPOOL}"); fi
echo "[step] cpu_args=${CPU_ARGS[*]} gpu_args=${GPU_ARGS[*]} pool_args=${POOL_ARGS[*]}"
exec mpiexec --hosts "${HOSTS}" -n "${TOTAL_RANKS}" --ppn "${RANKS_PER_NODE}" \
  "${CPU_ARGS[@]}" "${GPU_ARGS[@]}" "${PW_BIN}" -in "${INPUT}" "${POOL_ARGS[@]}"
