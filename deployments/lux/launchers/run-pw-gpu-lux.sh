#!/bin/bash
#SBATCH -J qe-pw-gpu
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -t 00:30:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# =============================================================================
# Run a Quantum ESPRESSO GPU executable on Lux with AMD MI355X (gfx950) OpenMP target
# offload: pw.x, neb.x, ph.x, hp.x, pp.x, dos.x, projwfc.x, or bands.x.
#
# This launcher pairs with: deployments/lux/setup/build-qe-gpu-lux.sh
# It loads the module stack used at build time and executes the program via srun
# with one MPI rank per GPU. Spread work over GPUs with k-point pools (-nk) for
# pw.x and ph.x, or images (-ni) for neb.x: plane-wave parallelization across
# ranks is slow without GPU-aware MPI.
#
# Usage (sbatch from the matsim-agents root; add -N/--gpus-per-node to override the
# defaults above; from another directory, export PROJECT_ROOT=/path/to/matsim-agents):
#   sbatch -A <account> -N 2 deployments/lux/launchers/run-pw-gpu-lux.sh input.in -nk 2
#   QE_EXE=neb.x sbatch -A <account> -N 2 deployments/lux/launchers/run-pw-gpu-lux.sh neb.in -ni 2
#   QE_EXE=ph.x sbatch -A <account> deployments/lux/launchers/run-pw-gpu-lux.sh ph.in
#
# Usage (inside an existing allocation):
#   bash deployments/lux/launchers/run-pw-gpu-lux.sh input.in -nk 2
#
# Environment overrides (defaults shown):
#   QE_EXE           = pw.x                    (any executable in install-gpu/bin)
#   QE_PREFIX        = <repo>/external/quantum-espresso/lux
#   PW_BIN           = ${QE_PREFIX}/install-gpu/bin/${QE_EXE}
#   ROCM_MODULE, AMD_LLVM_MODULE, MPI_MODULE, FFTW_MODULE, AMDBLIS_MODULE,
#   AMDLIBFLAME_MODULE: the stack the build used
#   GPUS_PER_NODE    = ${SLURM_GPUS_PER_NODE:-1}
#   NRANKS           = nodes * GPUS_PER_NODE   (one MPI rank per GPU)
#   OMP_NUM_THREADS  = 1
#   OMP_TARGET_OFFLOAD = MANDATORY             (fail instead of running on the host)
#   QE_GPU_TRACE     = 0   (1: trace every rank with rocprofv3 and fail unless each
#                           rank dispatched OpenMP target kernels to its GPU)
#   QE_GPU_TRACE_DIR = qe-gpu-trace-${SLURM_JOB_ID}   (must not already hold rank traces)
#   MATSIM_QE_GPU_TELEMETRY_DIR = unset  (set: sample rocm-smi on every node during the
#                           run, keep the log there, and fail if no GPU activity is seen)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
# sbatch runs a spooled copy of this script, so fall back to PROJECT_ROOT or the submit directory.
[[ -f "${REPO}/pyproject.toml" ]] || REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
[[ -f "${REPO}/pyproject.toml" ]] || REPO=""

QE_EXE="${QE_EXE:-pw.x}"
QE_PREFIX="${QE_PREFIX:-${REPO:+${REPO}/external/quantum-espresso/lux}}"
if [[ -z "${PW_BIN:-}" && -n "${QE_PREFIX}" ]]; then
  # Prefer an install-gpu tree; otherwise QE_RELEASE_DIR, else the most recently built release/*-gpu-* tree.
  PW_BIN="${QE_PREFIX}/install-gpu/bin/${QE_EXE}"
  if [[ ! -x "${PW_BIN}" ]]; then
    [[ -n "${QE_RELEASE_DIR:-}" ]] && PW_BIN="${QE_PREFIX}/release/${QE_RELEASE_DIR}/bin/${QE_EXE}"
    for _d in $(ls -dt "${QE_PREFIX}"/release/*-gpu-*/bin 2>/dev/null); do
      [[ -n "${QE_RELEASE_DIR:-}" ]] && break
      [[ -x "${_d}/${QE_EXE}" ]] && { PW_BIN="${_d}/${QE_EXE}"; break; }
    done
  fi
fi
ROCM_MODULE="${ROCM_MODULE:-rocm/7.2.4}"
AMD_LLVM_MODULE="${AMD_LLVM_MODULE:-amd-llvm/7.2.4}"
MPI_MODULE="${MPI_MODULE:-openmpi/5.0.10}"
FFTW_MODULE="${FFTW_MODULE:-amdfftw/5.3}"
AMDBLIS_MODULE="${AMDBLIS_MODULE:-amdblis/5.3}"
AMDLIBFLAME_MODULE="${AMDLIBFLAME_MODULE:-amdlibflame/5.3}"
QE_GPU_TRACE="${QE_GPU_TRACE:-0}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <input-file> [extra ${QE_EXE} args...]" >&2
  exit 2
fi
INPUT="$1"; shift
[[ -n "${PW_BIN}" ]] || { echo "Submit from the matsim-agents root, or set PROJECT_ROOT or PW_BIN" >&2; exit 2; }
[[ -f "${INPUT}" ]] || { echo "Input file not found: ${INPUT}" >&2; exit 2; }
[[ -x "${PW_BIN}" ]] || { echo "${QE_EXE} not found or not executable: ${PW_BIN}" >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a Slurm allocation (sbatch or salloc)" >&2; exit 2; }

GPUS_PER_NODE="${GPUS_PER_NODE:-${SLURM_GPUS_PER_NODE:-1}}"
GPUS_PER_NODE="${GPUS_PER_NODE##*:}"
NNODES="${SLURM_JOB_NUM_NODES:-1}"
NRANKS="${NRANKS:-$((NNODES * GPUS_PER_NODE))}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OMP_TARGET_OFFLOAD="${OMP_TARGET_OFFLOAD:-MANDATORY}"

module reset
module load "${ROCM_MODULE}"
module load "${AMD_LLVM_MODULE}"
module load "${MPI_MODULE}"
module load "${FFTW_MODULE}"
module load "${AMDBLIS_MODULE}"
module load "${AMDLIBFLAME_MODULE}"
# REPO may be an unrelated project (any pyproject.toml in the submit directory), so test for the helper itself.
UCX_ENV="${REPO:+${REPO}/deployments/lux/launchers/_lux-ucx-env.sh}"
if [[ -n "${UCX_ENV}" && -f "${UCX_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${UCX_ENV}"
else
  echo "WARNING: _lux-ucx-env.sh not found (set PROJECT_ROOT to the matsim-agents root); multi-node UCX defaults not applied" >&2
fi

echo "=========================================="
echo "QE ${QE_EXE} GPU run on Lux"
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "Program:     ${PW_BIN}"
echo "Input:       ${INPUT}"
echo "Nodes:       ${NNODES}    GPUs/node: ${GPUS_PER_NODE}"
echo "MPI ranks:   ${NRANKS}    OMP threads/rank: ${OMP_NUM_THREADS}"
echo "GPU trace:   ${QE_GPU_TRACE}"
echo "=========================================="

SRUN=(srun --nodes="${NNODES}" --ntasks="${NRANKS}" --ntasks-per-node="${GPUS_PER_NODE}" --gpus-per-task=1)
if [[ "${QE_GPU_TRACE}" == "1" ]]; then
  export PW_BIN
  export QE_GPU_TRACE_DIR="${QE_GPU_TRACE_DIR:-${PWD}/qe-gpu-trace-${SLURM_JOB_ID}}"
  # Rank traces left by an earlier run would be counted as evidence for this one.
  if compgen -G "${QE_GPU_TRACE_DIR}/rank-*" > /dev/null; then
    echo "ERROR: ${QE_GPU_TRACE_DIR} already holds rank traces; remove it or set QE_GPU_TRACE_DIR" >&2
    exit 2
  fi
  RUNNER=("${SRUN[@]}" bash -c '
    dir="${QE_GPU_TRACE_DIR}/rank-${SLURM_PROCID}-$(hostname)"
    mkdir -p "${dir}"
    exec rocprofv3 --kernel-trace --memory-copy-trace \
      --output-directory "${dir}" --output-file trace -f csv -- "${PW_BIN}" "$@"
  ' rank -in "${INPUT}" "$@")
else
  RUNNER=("${SRUN[@]}" "${PW_BIN}" -in "${INPUT}" "$@")
fi

if [[ -n "${MATSIM_QE_GPU_TELEMETRY_DIR:-}" ]]; then
  # Test jobs set this directory to require observed activity, not just GPU allocation.
  [[ -n "${REPO}" ]] || { echo "MATSIM_QE_GPU_TELEMETRY_DIR needs the matsim-agents root (set PROJECT_ROOT)" >&2; exit 2; }
  source "${REPO}/deployments/common/qe_gpu_telemetry.sh"
  telemetry_log="${MATSIM_QE_GPU_TELEMETRY_DIR}/${QE_EXE%.x}-${SLURM_JOB_ID}-${BASHPID}.log"
  # Lux nodes are shared and a job may hold more GPUs than this run uses: Slurm hides other
  # jobs' GPUs from rocm-smi, and this makes validation reject samples that list more GPUs
  # per node than QE runs on.
  export MATSIM_QE_GPUS_PER_NODE="${GPUS_PER_NODE}"
  qe_gpu_telemetry_exec lux "${telemetry_log}" "${RUNNER[@]}"
else
  "${RUNNER[@]}"
fi
[[ "${QE_GPU_TRACE}" == "1" ]] || exit 0

echo "GPU kernel dispatches per MPI rank (${QE_GPU_TRACE_DIR}):"
traced=0
for trace in "${QE_GPU_TRACE_DIR}"/rank-*/trace_kernel_trace.csv; do
  [[ -f "${trace}" ]] || continue
  total=$(grep -c '^"KERNEL_DISPATCH"' "${trace}" || true)
  openmp=$(grep -c '"__omp_offloading_' "${trace}" || true)
  echo "  $(basename "$(dirname "${trace}")"): ${total} total, ${openmp} OpenMP target"
  [[ "${openmp}" -gt 0 ]] || { echo "ERROR: no OpenMP target kernels on this rank" >&2; exit 1; }
  traced=$((traced + 1))
done
[[ "${traced}" -eq "${NRANKS}" ]] || { echo "ERROR: ${traced} of ${NRANKS} ranks produced a GPU kernel trace" >&2; exit 1; }
echo "All ${NRANKS} ranks ran OpenMP target kernels on a GPU."
