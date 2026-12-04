#!/bin/bash
#SBATCH -J matsim-al
#SBATCH -N 3
#SBATCH --gpus-per-node=8
#SBATCH -t 12:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# =============================================================================
# run-active-learning-lux.sh
#
# Single-job orchestrator for the MLIP <-> QE active-learning loop on Lux (MI355X).
# The driver (Python) runs in the parent shell inside the project venv. Each pw.x single-point is an
# srun step via _qe-step-lux.sh, which loads the Lux ROCm/OpenMPI module stack itself (the QE stack
# is not loaded in the driver shell). Point the AL config's pw_wrapper at _qe-step-lux.sh and set
# resources to deployments/lux/resources/active-learning.yaml.
#
# Required: AL_CONFIG   path to the AL YAML config
# Optional: PROJECT_ROOT (default: submit directory), VENV_ROOT = conda prefix (default ${PROJECT_ROOT}/.venv), LOG_LEVEL (default INFO)
# Add the site's partition/account at submit time (-p, -A); they are not baked in here.
#
# Usage:
#   sbatch -A <account> --export=ALL,AL_CONFIG=/path/to/al.yaml \
#       deployments/lux/launchers/run-active-learning-lux.sh
# =============================================================================

set -euo pipefail

# sbatch runs a spooled copy of this script, so BASH_SOURCE does not point into the repo:
# prefer PROJECT_ROOT, then the submit directory (submit from the repo root), then the script path.
if [[ -z "${PROJECT_ROOT:-}" ]]; then
  for _c in "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." 2>/dev/null && pwd)"; do
    [[ -n "${_c}" && -f "${_c}/pyproject.toml" ]] && { PROJECT_ROOT="${_c}"; break; }
  done
fi
[[ -f "${PROJECT_ROOT:?export PROJECT_ROOT}/pyproject.toml" ]] || { echo "ERROR: PROJECT_ROOT has no pyproject.toml: ${PROJECT_ROOT}" >&2; exit 2; }

AL_CONFIG="${AL_CONFIG:-}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"
VENV_ROOT="${VENV_ROOT:-${PROJECT_ROOT}/.venv}"

[[ -n "${AL_CONFIG}" ]] || { echo "ERROR: AL_CONFIG must be set." >&2; exit 2; }
[[ -f "${AL_CONFIG}" ]] || { echo "ERROR: AL_CONFIG file not found: ${AL_CONFIG}" >&2; exit 2; }
[[ -d "${VENV_ROOT}" ]] || { echo "ERROR: conda environment not found: ${VENV_ROOT}" >&2; exit 2; }

# The Lux environment is a conda prefix (deployments/lux/setup/install.sh), not a venv.
# shellcheck disable=SC1091
source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
# shellcheck disable=SC1091
source activate "${VENV_ROOT}"
cd "${PROJECT_ROOT}"
# The pinned HydraGNN checkout (docs/hydragnn-frozen-source.md); never another hydragnn.
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "matsim-agents active-learning loop on Lux"
echo "Date: $(date)  Host: $(hostname)  Nodes: ${SLURM_JOB_NUM_NODES:-?}  JobID: ${SLURM_JOB_ID:-local}"
echo "AL_CONFIG: ${AL_CONFIG}  VENV_ROOT: ${VENV_ROOT}"

exec python -m matsim_agents.cli al run "${AL_CONFIG}" --log-level "${LOG_LEVEL}"
