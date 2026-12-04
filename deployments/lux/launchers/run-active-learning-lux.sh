#!/bin/bash
#SBATCH -J matsim-al
#SBATCH -N 3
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
# Optional: PROJECT_ROOT, VENV_ROOT (default ${PROJECT_ROOT}/.venv), LOG_LEVEL (default INFO)
# Add the site's partition/account at submit time (-p, -A); they are not baked in here.
#
# Usage:
#   sbatch -A <account> --export=ALL,AL_CONFIG=/path/to/al.yaml \
#       deployments/lux/launchers/run-active-learning-lux.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)}"
[[ ! -f "${PROJECT_ROOT}/pyproject.toml" ]] && PROJECT_ROOT=${PROJECT_ROOT:?export PROJECT_ROOT}

AL_CONFIG="${AL_CONFIG:-}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"
VENV_ROOT="${VENV_ROOT:-${PROJECT_ROOT}/.venv}"

[[ -n "${AL_CONFIG}" ]] || { echo "ERROR: AL_CONFIG must be set." >&2; exit 2; }
[[ -f "${AL_CONFIG}" ]] || { echo "ERROR: AL_CONFIG file not found: ${AL_CONFIG}" >&2; exit 2; }
[[ -d "${VENV_ROOT}" ]] || { echo "ERROR: venv not found: ${VENV_ROOT}" >&2; exit 2; }

# shellcheck disable=SC1091
source "${VENV_ROOT}/bin/activate"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "matsim-agents active-learning loop on Lux"
echo "Date: $(date)  Host: $(hostname)  Nodes: ${SLURM_JOB_NUM_NODES:-?}  JobID: ${SLURM_JOB_ID:-local}"
echo "AL_CONFIG: ${AL_CONFIG}  VENV_ROOT: ${VENV_ROOT}"

exec python -m matsim_agents.cli al run "${AL_CONFIG}" --log-level "${LOG_LEVEL}"
