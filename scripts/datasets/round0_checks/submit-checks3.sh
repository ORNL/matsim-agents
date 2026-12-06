#!/bin/bash
# Third batch of round-0 checks: Cr54 starting-magnetization sensitivity (user request 2026-12-05).
# Structures: build_checks3.py. Worktree matsim-agents-checks3, detached at 71ce33d5
# (electron_maxstep 300; otherwise the QE code and settings of the batch-1/2 checks, 100/1200,
# degauss 0.010, conv_thr 1e-9). Each set: 4 nodes, one frame per node at 8 GPUs, plus an
# afterany continuation that resumes QE checkpoints. Job ids are appended to submitted.tsv.
set -euo pipefail
REPO=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents-checks3
C=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k444/checks
export PSEUDO_DIR=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/pslibrary-1.0.0-pbe-paw
export GPU_THREADS=16
JL="${REPO}/deployments/lux/jobs/job-finetune-round-lux.sh"
LOG="${C}/submitted.tsv"
cd "${REPO}"
[[ "$(git rev-parse --short=8 HEAD)" == "71ce33d5" ]] || { echo "checks3 worktree moved" >&2; exit 1; }
sub() { local what=$1; shift; local id; id=$(sbatch --parsable -A lrn130 "$@"); id=${id%%;*}
  printf '%s\t%s\t%s\n' "${id}" "${what}" "$*" >> "${LOG}"; echo "${id}"; }
pair() { local name=$1 set=$2 a
  a=$(sub "${name}-l1" -N 4 -t 04:00:00 -J "ft-r0-${name}" -o "${C}/${set}/jobs/%x-%j.out" \
    --export="ALL,GPUS_PER_FRAME=8" "${JL}" "${C}/${set}")
  sub "${name}-l2" -N 4 -t 03:00:00 -J "ft-r0-${name}" -d "afterany:${a}" \
    -o "${C}/${set}/jobs/%x-%j.out" --export="ALL,GPUS_PER_FRAME=8" "${JL}" "${C}/${set}" \
    > /dev/null; }
echo "# batch 3 at $(git rev-parse HEAD) $(date -Is)" >> "${LOG}"
pair smag005 startmag005
pair smag010 startmag010
pair smag030 startmag030
tail -n 7 "${LOG}"
