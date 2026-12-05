#!/bin/bash
#SBATCH -J mlip-qual
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 20:00:00
#SBATCH --gpus=1
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
# =============================================================================
# MLIP qualification gate for a HydraGNN checkpoint on one Lux GPU. Runs the campaign stage
# mlip_qualification (ai4science-studio, campaigns/w-alloy-lux) and writes
# $OUTPUT_DIR/mlip-qualification/qualification.json; model-qualification.json is only written
# when the gate passes. A failed gate is a valid result (exit non-zero), not a pipeline error:
# do not dispatch cascades, and do not skip or relax the gate.
#
#   sbatch -A <account> deployments/lux/jobs/job-mlip-qualification-lux.sh
#
# Required environment:
#   MATSIM_AGENTS_REPO          engine checkout at the campaign pin or a descendant. A job reads
#                               the live checkout, so use a dedicated worktree, never one that is
#                               rebased while jobs run. The stage refuses an unrelated commit (exit 7).
#   MATSIM_PY                   python with matsim_agents dependencies
#   OUTPUT_DIR                  run directory (results under mlip-qualification/)
#   MATSIM_HYDRAGNN_LOGDIR      model directory (config.json next to the checkpoint)
#   MATSIM_HYDRAGNN_CHECKPOINT  checkpoint .pk file
#   STUDIO_STAGE                path to campaigns/w-alloy-lux/stages/mlip_qualification.sh
# HydraGNN code comes only from the pinned checkout (deployments/common/hydragnn-env.sh, see
# docs/hydragnn-frozen-source.md); the job fails if it is not at the pinned commit.
# Slurm: no -c on Lux; --gpus=1 is required; pytest-style tools need gcc/14.4.0.
# =============================================================================
set -euo pipefail
for v in MATSIM_AGENTS_REPO MATSIM_PY OUTPUT_DIR MATSIM_HYDRAGNN_LOGDIR \
         MATSIM_HYDRAGNN_CHECKPOINT STUDIO_STAGE; do
  [[ -n "${!v:-}" ]] || { echo "set ${v}" >&2; exit 2; }
done
[[ -f "${STUDIO_STAGE}" ]] || { echo "STUDIO_STAGE not found: ${STUDIO_STAGE}" >&2; exit 2; }
module load gcc/14.4.0
source "${MATSIM_AGENTS_REPO}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
mkdir -p "${OUTPUT_DIR}/logs"
export RUN=1 MATSIM_HYDRAGNN_GATE=1
bash "${STUDIO_STAGE}"
