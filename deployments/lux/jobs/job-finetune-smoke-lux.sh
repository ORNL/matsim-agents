#!/bin/bash
#SBATCH -J ft-smoke
#SBATCH -t 01:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# =============================================================================
# Infrastructure smoke test of job-finetune-round-lux.sh before a round is labelled. It runs on
# the frames of `finetune_round0.py smoke --out <dir>`, in that directory and not in the dataset:
#   STAGE=first    2-atom Cr AFM/FM and W NM cells must finish with sound moments and collect;
#                  the round-0 54-atom W27Cr27 AFM cell must stop at its checkpoint with saved state.
#   STAGE=resumed  (chained afterok) the 54-atom cell's next segment must restart from that state.
# Exit status 0 only when the stage passes, so round jobs can depend on it with afterok.
#
#   sbatch -A <account> -o <dir>/jobs/%x-%j.out --export=ALL,STAGE=first \
#       deployments/lux/jobs/job-finetune-smoke-lux.sh <dir>
# =============================================================================
set -euo pipefail
[[ $# -eq 1 ]] || { echo "usage: $0 <smoke_dir>" >&2; exit 2; }
OUT="$(cd "$1" && pwd)"
REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${REPO}"
: "${STAGE:?set STAGE=first or STAGE=resumed}"
bash deployments/lux/jobs/job-finetune-round-lux.sh "${OUT}" || echo "[smoke] label rc=$?"
"${MATSIM_PY:-${REPO}/.venv/bin/python}" scripts/datasets/finetune_round0.py smoke-check --out "${OUT}" \
  --stage "${STAGE}"
