#!/bin/bash
# Submit: sbatch --parsable -q debug -A LRN110 --job-name=qe-kconv --output=slurm-%j.out \
#   --error=slurm-%j.err qe_kconv_job.sbatch   (KCONV_DIR set via --export=ALL,KCONV_DIR=...)
# Runs the k-point meshes in order (coarse to dense) so partial results survive a timeout.
#SBATCH -p batch
#SBATCH -N 4
#SBATCH --gpus-per-node=8
#SBATCH -t 02:00:00

set -uo pipefail

REPO="${PROJECT_ROOT:-/lustre/orion/lrn110/proj-shared/matsim-agents}"
PW_BIN="${PW_BIN:-${REPO}/external/quantum-espresso/install-gpu/bin/pw.x}"
KCONV_DIR="${KCONV_DIR:?set KCONV_DIR to the prepared test directory}"
# Absolute, so the per-mesh cd below cannot invalidate a relative path.
KCONV_DIR="$(cd "${KCONV_DIR}" && pwd)" || { echo "KCONV_DIR not found: ${KCONV_DIR}" >&2; exit 2; }

[[ -x "${PW_BIN}" ]] || { echo "pw.x not found: ${PW_BIN}" >&2; exit 2; }

module reset
# pw.x is built against the site-default cpe (cray-mpich 9.1, rocm 7.2.0).
module load PrgEnv-cray craype-accel-amd-gfx90a rocm/7.2.0 cray-fftw

export OMP_NUM_THREADS=7
export OMP_TARGET_OFFLOAD=MANDATORY
export MPICH_GPU_SUPPORT_ENABLED=1
if [[ -n "${SLURM_JOB_ID:-}${MATSIM_QE_GPU_TELEMETRY_REQUIRED:-}" ]]; then
  source "${REPO}/deployments/common/qe_gpu_telemetry.sh"
  MATSIM_QE_GPU_TELEMETRY_DIR="${MATSIM_QE_GPU_TELEMETRY_DIR:-${KCONV_DIR}/qe-gpu-telemetry}"
  mkdir -p "${MATSIM_QE_GPU_TELEMETRY_DIR}"
fi

NRANKS=$(( SLURM_JOB_NUM_NODES * 8 ))
NPOOL="${NPOOL:-16}"
# Slurm reports COMPLETED whatever pw.x did, so a mesh counts as successful only if srun
# exited 0 and pw.out shows a converged SCF and JOB DONE. Any failure makes the job fail.
failed=0
for mesh in 4 6 8; do
  cd "${KCONV_DIR}/k${mesh}" || exit 2
  echo "[kconv] mesh ${mesh} start $(date)"
  RUNNER=(srun -N"${SLURM_JOB_NUM_NODES}" -n"${NRANKS}" -c7 --threads-per-core=1 --cpu-bind=cores \
    --gpus-per-node=8 --gpu-bind=closest \
    "${PW_BIN}" -npool "${NPOOL}" -in pw.in)
  if [[ -n "${MATSIM_QE_GPU_TELEMETRY_DIR:-}" ]]; then
    qe_gpu_telemetry_exec frontier "${MATSIM_QE_GPU_TELEMETRY_DIR}/k${mesh}.log" \
      "${RUNNER[@]}" > pw.out 2> pw.err
  else
    "${RUNNER[@]}" > pw.out 2> pw.err
  fi
  rc=$?
  if (( rc == 0 )) && grep -q 'convergence has been achieved' pw.out \
      && grep -q 'JOB DONE' pw.out; then
    echo "[kconv] mesh ${mesh} OK exit ${rc} $(date)"
  else
    echo "[kconv] mesh ${mesh} FAILED exit ${rc} (no converged SCF or no JOB DONE) $(date)" >&2
    failed=1
  fi
done
exit "${failed}"
