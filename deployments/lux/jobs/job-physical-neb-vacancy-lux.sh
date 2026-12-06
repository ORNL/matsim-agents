#!/bin/bash
#SBATCH -J physical-neb-vacancy
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 06:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
# ---------------------------------------------------------------------------
# Vacancy-migration NEB with QE on one Lux node (GPU build), with scripts/neb/physical_neb_vacancy.py.
# Steps: unit-cell vc-relax for the lattice constant, fixed-cell relaxation of both hop endpoints,
# then a climbing-image neb.x run. Lux port of deployments/frontier/jobs/job-physical-neb-vacancy-frontier.sh.
#
# Default: bcc W in a 2x2x2 conventional supercell (15 atoms), PAW pslibrary 1.0.0, 180/2160 Ry,
# mv 0.01 Ry (the W-alloy campaign settings, 2026-12-05), 18^3 unit-cell and 9^3 supercell
# k-meshes (the meshes chosen at the 54-atom 6x6x6 density; owner table 2026-12-05 fixes 54-atom
# 6x6x6 and 1,024-atom 3x3x3),
# all 8 GPUs per image (8 k-pools). The result is a single-setting barrier in this cell: supercell
# and image-count convergence are not tested. It serves as the DFT reference for an MLIP NEB in
# the same cell.
#
#   sbatch -A <account> deployments/lux/jobs/job-physical-neb-vacancy-lux.sh
#
# Environment: PROJECT_ROOT, QE_RELEASE (directory with bin/pw.x and bin/neb.x), MATSIM_PSEUDO_DIR,
# PHYS_NEB_DIR, MATSIM_NEB_ELEMENT (W), MATSIM_NEB_STRUCTURE (bcc), MATSIM_NEB_PSEUDO_FILE,
# MATSIM_NEB_LATTICE_GUESS (3.184), MATSIM_NEB_ARGS (extra driver arguments, e.g. --resume),
# PHYS_NEB_RANKS (8), PHYS_NEB_THREADS (4), PHYS_NEB_NPOOL (pw.x and neb.x k-pools; default RANKS).
# A rerun in the same PHYS_NEB_DIR reuses finished relaxations with an identical pw.in.
# ---------------------------------------------------------------------------
set -euo pipefail
REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[[ -f "${REPO}/pyproject.toml" ]] || { echo "set PROJECT_ROOT to the matsim-agents root" >&2; exit 2; }
QE_RELEASE="${QE_RELEASE:-${REPO}/external/quantum-espresso/lux/release/develop_omp5-gpu-47ac73d3}"
PW_BIN="${QE_RELEASE}/bin/pw.x"; NEB_BIN="${QE_RELEASE}/bin/neb.x"
PSEUDO_DIR="${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR to the pslibrary 1.0.0 PBE PAW directory}"
ELEMENT="${MATSIM_NEB_ELEMENT:-W}"
STRUCTURE="${MATSIM_NEB_STRUCTURE:-bcc}"
PSEUDO_FILE="${MATSIM_NEB_PSEUDO_FILE:-${ELEMENT}.pbe-spn-kjpaw_psl.1.0.0.UPF}"
LATTICE_GUESS="${MATSIM_NEB_LATTICE_GUESS:-3.184}"
WORK_DIR="${PHYS_NEB_DIR:-${REPO}/.hpc-build/lux/physical-neb-vacancy/${SLURM_JOB_ID:-local}}"
RANKS="${PHYS_NEB_RANKS:-8}"; THREADS="${PHYS_NEB_THREADS:-4}"
# pw.x k-point pools for the relaxations (_qe-step-lux.sh passes -nk only when QE_NPOOL is set;
# without it all ranks split one k-point's FFT and the 2-atom vc-relax takes over an hour).
export QE_NPOOL="${PHYS_NEB_NPOOL:-${RANKS}}"
PW_LAUNCHER="${REPO}/deployments/lux/launchers/_qe-step-lux.sh"
NEB_LAUNCHER="${REPO}/deployments/lux/launchers/_qe-neb-step-lux.sh"
PYTHON="${MATSIM_PY:-${REPO}/.venv/bin/python}"
for f in "${PW_BIN}" "${NEB_BIN}" "${PYTHON}"; do [[ -x "${f}" ]] || { echo "not executable: ${f}" >&2; exit 2; }; done
[[ -f "${PSEUDO_DIR}/${PSEUDO_FILE}" ]] || { echo "pseudopotential not found: ${PSEUDO_DIR}/${PSEUDO_FILE}" >&2; exit 2; }
mkdir -p "$(dirname "${WORK_DIR}")"

# shellcheck disable=SC1091
source /sw/lux/init/profile
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
export PYTHONNOUSERSITE=1 UCX_LOG_LEVEL=error PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "vacancy NEB: ${ELEMENT} ${STRUCTURE} on $(hostname), job ${SLURM_JOB_ID:-local}; work dir ${WORK_DIR}"

# shellcheck disable=SC2086
"${PYTHON}" "${REPO}/scripts/neb/physical_neb_vacancy.py" \
  --workdir "${WORK_DIR}" --pseudo-dir "${PSEUDO_DIR}" --pseudo-file "${PSEUDO_FILE}" \
  --pw-bin "${PW_BIN}" --neb-bin "${NEB_BIN}" \
  --element "${ELEMENT}" --structure "${STRUCTURE}" --lattice-guess "${LATTICE_GUESS}" \
  --repeats 2 2 2 --kpts-unit 18 --kpts-super 9 \
  --ecutwfc 180 --ecutrho 2160 --degauss 0.01 \
  --nimage 1 --npool "${QE_NPOOL}" --pw-timeout-sec 7200 --neb-timeout-sec 18000 \
  --pw-launcher bash "${PW_LAUNCHER}" "{work_dir}" "${PW_BIN}" "{input}" 1 "${RANKS}" "${THREADS}" \
  --neb-launcher bash "${NEB_LAUNCHER}" "${RANKS}" "${THREADS}" \
  ${MATSIM_NEB_ARGS:-}
echo "summary: ${WORK_DIR}/physical-neb-summary.json"
