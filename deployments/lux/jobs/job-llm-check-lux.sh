#!/bin/bash
#SBATCH -J matsim-llm-check
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# ---------------------------------------------------------------------------
# Qualify one locally stored model through a live vLLM server on Lux
# (AMD MI355X, ROCm 7.2.4 for vLLM).
#
# `matsim-agents resources serve` starts the server described by a resource
# layout on the GPUs it assigns, waits for the exact served model, runs the
# shared six-stage LLM check (deployments/common/run-llm-check.sh), and stops
# the server. The scientific portability suite has no Lux configuration, so it
# is not run here.
#
# Required at submission:
#   PROJECT_ROOT       matsim-agents checkout (needed when the scheduler spools the script)
#
# Optional:
#   MATSIM_RESOURCES           layout with one server (default:
#                              deployments/lux/resources/llm-check.yaml)
#   MODEL_ROOT                 directory of model snapshots (default: $PROJ/models)
#   MATSIM_PY                  client python (default: $REPO/.venv/bin/python)
#   MATSIM_LLM_CONCURRENCY     simultaneous qualification requests (default: 1)
#
# Preview the placement first: matsim-agents resources plan <layout>
#
# Submit with the site allocation supplied to sbatch, not embedded here:
#   PROJECT_ROOT=$PWD sbatch -A <allocation> deployments/lux/jobs/job-llm-check-lux.sh
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
RUNTIME_ENV="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)}/deployments/common/runtime-env.sh"
[[ -f "${RUNTIME_ENV}" ]] || { echo "ERROR: export PROJECT_ROOT before submission" >&2; exit 2; }
source "${RUNTIME_ENV}"
REPO="$(resolve_repo_root "${SCRIPT_DIR}")"
PROJ="$(dirname "${REPO}")"
PY="${MATSIM_PY:-${REPO}/.venv/bin/python}"
[[ -x "${PY}" ]] || { echo "ERROR: client python not found: ${PY} (set MATSIM_PY)" >&2; exit 2; }
VENV="$(cd "$(dirname "${PY}")/.." && pwd)"
init_run_dirs "${PROJ}" "llm-check-lux" "${SLURM_JOB_ID:-$$}"
export PROJECT_ROOT="${REPO}" MODEL_ROOT="${MODEL_ROOT:-${PROJ}/models}"
RESOURCES="${MATSIM_RESOURCES:-${REPO}/deployments/lux/resources/llm-check.yaml}"
[[ -d "${MODEL_ROOT}" ]] || { echo "ERROR: model directory not found: ${MODEL_ROOT}" >&2; exit 2; }
[[ -f "${RESOURCES}" ]] || { echo "ERROR: resource layout not found: ${RESOURCES}" >&2; exit 2; }

set +eu
source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 miniforge3/26.3.2-3
source activate "${VENV}"
set -eu
# run-llm-check.sh calls python3 and matsim-agents from PATH: they must come from the client env.
export PATH="${VENV}/bin:${PATH}"
cd "${REPO}"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ftp_proxy FTP_PROXY all_proxy ALL_PROXY
export no_proxy='*' NO_PROXY='*'
unset MATSIM_RUN_PORTABILITY

matsim-agents resources plan "${RESOURCES}"
FACILITY=lux RUN_DIR="${RUN_DIR}" \
  matsim-agents resources serve "${RESOURCES}" --output "${RUN_DIR}/llm-servers" -- \
  bash "${REPO}/deployments/common/run-llm-check.sh"

echo "[$(date)] LLM deployment qualification complete"
echo "  Run root:    ${RUN_DIR}"
echo "  Server logs: ${RUN_DIR}/llm-servers"
