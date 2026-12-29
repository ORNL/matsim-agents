#!/bin/bash
# =============================================================================
# _qe-step-cpu-lux.sh
#
# Inner-step launcher for ONE pw.x single-point with the Lux CPU build of Quantum ESPRESSO.
# Same interface as _qe-step-lux.sh, so a dft.qe config can point pw_wrapper at it:
#
#   bash _qe-step-cpu-lux.sh <work_dir> <pw_bin> <input_file> <nodes> <ranks_per_node> <threads_per_rank>
#
# Small cells (a few atoms, dense k-meshes) run faster on CPU cores than on one GPU (see
# docs/quantum-espresso-lux.md). Run inside a Slurm allocation; each call is its own srun step
# (--exact, no GPUs), so several run side by side on the node's cores.
# Environment: QE_NPOOL (k-point pools, default: one per rank), QE_CPU_MODULE (default
# quantum-espresso/develop_omp5-cpu from <repo>/external/quantum-espresso/lux/modulefiles).
# =============================================================================
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 <work_dir> <pw_bin> <input_file> <nodes> <ranks_per_node> <threads_per_rank>" >&2
  exit 2
fi
WORK_DIR="$1"; PW_BIN="$2"; INPUT="$3"; NNODES="$4"; RANKS_PER_NODE="$5"; THREADS_PER_RANK="$6"
TOTAL_RANKS=$(( NNODES * RANKS_PER_NODE ))
[[ -d "${WORK_DIR}" ]] || { echo "work_dir not a directory: ${WORK_DIR}" >&2; exit 2; }
[[ -x "${PW_BIN}"   ]] || { echo "pw.x not executable: ${PW_BIN}" >&2; exit 2; }
[[ -f "${INPUT}"    ]] || { echo "input file missing: ${INPUT}" >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The driver shell runs a Python venv; its libraries must not shadow the QE build's.
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
REPO="${REPO:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
if command -v module >/dev/null 2>&1 || [[ -f /sw/lux/init/profile ]]; then
  # shellcheck disable=SC1091
  command -v module >/dev/null 2>&1 || source /sw/lux/init/profile
  module reset >/dev/null 2>&1
  # The modulefiles sit next to the release the binary comes from
  # (<qe>/lux/release/<build>/bin/pw.x -> <qe>/lux/modulefiles), so a git worktree without its
  # own external/ still finds them. Fall back to <repo>/external for other layouts.
  MODULE_DIR="$(cd "$(dirname "${PW_BIN}")/../../.." && pwd)/modulefiles"
  [[ -d "${MODULE_DIR}" ]] || MODULE_DIR="${REPO}/external/quantum-espresso/lux/modulefiles"
  [[ -d "${MODULE_DIR}" ]] || { echo "QE modulefiles not found next to ${PW_BIN}" >&2; exit 2; }
  module use "${MODULE_DIR}"
  module load "${QE_CPU_MODULE:-quantum-espresso/develop_omp5-cpu}"
fi
export OMP_NUM_THREADS="${THREADS_PER_RANK}" OMP_PLACES=cores OMP_PROC_BIND=close
# Modulefiles from builds before #130 lack this; without it ScaLAPACK runs abort in MPI_Finalize.
export OMPI_MPI_THREAD_LEVEL="${OMPI_MPI_THREAD_LEVEL:-serialized}"
if (( NNODES == 1 )); then
  # On one node, UCX's InfiniBand RC endpoints (opened by the UCC collectives) time out for
  # GPU-less steps that run beside GPU steps ("error modifying QP to RTR"); shared memory suffices.
  export UCX_TLS="${UCX_TLS:-self,sm}" OMPI_MCA_coll_ucc_enable="${OMPI_MCA_coll_ucc_enable:-0}"
fi
# UCX warnings ("transports 'rocm_copy','rocm_ipc' are not available") go to the same stream as
# pw.x output and can split a line of it, which breaks the output parser.
export UCX_LOG_LEVEL="${UCX_LOG_LEVEL:-error}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_lux-ucx-env.sh"

cd "${WORK_DIR}"
INPUT_NAME="$(basename "${INPUT}")"
NODE_ARGS=()
[[ -n "${MATSIM_ASSIGNED_NODES:-}" ]] && NODE_ARGS=(--nodelist "${MATSIM_ASSIGNED_NODES}")
NPOOL="${QE_NPOOL:-${TOTAL_RANKS}}"
echo "[qe-step-cpu] $(date) host=$(hostname) ranks=${TOTAL_RANKS} threads=${THREADS_PER_RANK} -nk ${NPOOL}"
exec srun --exact "${NODE_ARGS[@]}" -N "${NNODES}" -n "${TOTAL_RANKS}" -c "${THREADS_PER_RANK}" \
  --cpu-bind=cores --gpus=0 "${PW_BIN}" -in "${INPUT_NAME}" -nk "${NPOOL}"
