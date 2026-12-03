#!/bin/bash
#SBATCH -J qe-gpu-smoke
#SBATCH -p batch
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 00:10:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -euo pipefail

# Slurm runs a spooled copy of this script, so fall back to the submit directory.
REPO="${PROJECT_ROOT:-$(d="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." 2>/dev/null && pwd)"; [[ -f "$d/pyproject.toml" ]] && echo "$d" || echo "${SLURM_SUBMIT_DIR:-$d}")}"
QE_PREFIX="${QE_PREFIX:-${REPO}/external/quantum-espresso}"
PW_BIN="${PW_BIN:-${QE_PREFIX}/install-gpu/bin/pw.x}"
ROCM_MODULE="${ROCM_MODULE:-rocm/7.2.0}"
WORK_DIR="${QE_SMOKE_DIR:-${REPO}/.hpc-build/frontier/qe-smoke/${SLURM_JOB_ID:-local}}"

[[ -x "${PW_BIN}" ]] || { echo "pw.x not found: ${PW_BIN}" >&2; exit 2; }
mkdir -p "${WORK_DIR}/tmp"
cd "${WORK_DIR}"
cat > pw.in <<EOF
&CONTROL
  calculation = 'scf'
  prefix = 'si'
  pseudo_dir = '${QE_PREFIX}/src/pseudo'
  outdir = '${WORK_DIR}/tmp'
  tprnfor = .true.
  tstress = .true.
/
&SYSTEM
  ibrav = 0
  nat = 8
  ntyp = 1
  ecutwfc = 40
  ecutrho = 320
  occupations = 'fixed'
/
&ELECTRONS
  conv_thr = 1.0d-8
/
ATOMIC_SPECIES
  Si 28.0850 Si_r.upf

CELL_PARAMETERS angstrom
  5.5000000000  0.0000000000  0.0000000000
  0.0000000000  5.5000000000  0.0000000000
  0.0000000000  0.0000000000  5.5000000000

ATOMIC_POSITIONS crystal
  Si 0.00 0.00 0.00
  Si 0.00 0.50 0.50
  Si 0.50 0.00 0.50
  Si 0.50 0.50 0.00
  Si 0.25 0.25 0.25
  Si 0.25 0.75 0.75
  Si 0.75 0.25 0.75
  Si 0.75 0.75 0.25

K_POINTS automatic
  6 6 6  0 0 0
EOF

module reset
# Same CPE_MODULE/CORE_MODULE/CCE_MODULE overrides as the build script.
if [[ -n "${CPE_MODULE:-}" ]]; then module load "${CPE_MODULE}"; fi
if [[ -n "${CORE_MODULE:-}" ]]; then module load "${CORE_MODULE}"; fi
module load PrgEnv-cray
module load "${CCE_MODULE:-cce}"
module load craype-accel-amd-gfx90a
module load "${ROCM_MODULE}"
module load cray-fftw

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-7}"
export OMP_TARGET_OFFLOAD=MANDATORY
export MPICH_GPU_SUPPORT_ENABLED=1
source "${REPO}/deployments/common/qe_gpu_telemetry.sh"
export MATSIM_QE_GPU_TELEMETRY_DIR="${WORK_DIR}/gpu-telemetry"

echo "QE GPU smoke test on $(hostname), job ${SLURM_JOB_ID:-local}"
echo "pw.x: ${PW_BIN}"
echo "GPU offload: mandatory; MPI ranks: 8; OpenMP threads/rank: ${OMP_NUM_THREADS}"
qe_gpu_telemetry_exec frontier "${MATSIM_QE_GPU_TELEMETRY_DIR}/pw-smoke.log" \
  srun -N1 -n8 -c"${OMP_NUM_THREADS}" --threads-per-core=1 --cpu-bind=cores \
  --gpus-per-node=8 --gpu-bind=closest "${PW_BIN}" -in pw.in > pw.out

grep -q 'convergence has been achieved' pw.out
grep -q '^!' pw.out
echo "QE SCF converged; result: ${WORK_DIR}/pw.out"