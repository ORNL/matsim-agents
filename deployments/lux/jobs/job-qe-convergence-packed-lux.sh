#!/bin/bash
#SBATCH -J qe-convergence
#SBATCH -o %x-%j.out
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# Run the pending decks of a numerical-convergence config on one Lux node's CPU cores. There are
# SLOTS decks side by side (default 8); each is a 12-rank srun step through resources.launcher.
#
#   sbatch -A <account> deployments/lux/jobs/job-qe-convergence-packed-lux.sh <config.yaml> [extra args]
#
# Extra args go to scripts/diagnostics/qe_convergence_packed.py (e.g. --min-atoms 16). Then run
#   python -m matsim_agents.workflows.numerical_convergence <config.yaml> collect   (then analyse)
set -euo pipefail
CONFIG="$1"; shift
REPO="${MATSIM_REPO:-$(cd "$(dirname "$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/.*Command=\([^ ]*\).*/\1/p')")/../../.." && pwd)}"
PY="${MATSIM_PY:-${REPO}/.venv/bin/python}"
# shellcheck disable=SC1091
source /sw/lux/init/profile
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
export PYTHONPATH="${REPO}/src" UCX_LOG_LEVEL=error
cd "${REPO}"
exec "${PY}" scripts/diagnostics/qe_convergence_packed.py "${CONFIG}" --slots "${SLOTS:-8}" "$@"
