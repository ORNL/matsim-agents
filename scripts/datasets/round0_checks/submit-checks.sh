#!/bin/bash
# k-point and cutoff checks of round 0 (user-approved 2026-12-05). Structures: build_checks.py.
# Kept as the record of the submission that ran on Lux (2026-12-05): paths and account are those of
# that run; edit them before reusing it.
# Run from the checks worktree matsim-agents-checks (detached at d993d883, the round-0 commit),
# with the round-0 job script and QE settings; 16 OpenMP threads per rank (128 cores per node).
# Job ids are appended to submitted.tsv next to this script.
set -euo pipefail
REPO=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents-checks
C=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k444/checks
export PSEUDO_DIR=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/pslibrary-1.0.0-pbe-paw
export GPU_THREADS=16
JL="${REPO}/deployments/lux/jobs/job-finetune-round-lux.sh"
LOG="${C}/submitted.tsv"
cd "${REPO}"
sub() { local what=$1; shift; local id; id=$(sbatch --parsable -A lrn130 "$@"); id=${id%%;*}
  printf '%s\t%s\t%s\n' "${id}" "${what}" "$*" >> "${LOG}"; echo "${id}"; }
echo "# submission at $(git rev-parse HEAD) $(date -Is)" >> "${LOG}"
# k-points, 100/1200: 4 nodes, one frame per node at a time on all 8 GPUs (npool 8).
A=$(sub kpts-l1 -N 4 -t 06:00:00 -J ft-r0-kchk -o "${C}/kpts/jobs/%x-%j.out" \
  --export=ALL,GPUS_PER_FRAME=8,SHARD_BASE=0,SHARD_TOTAL=4 "${JL}" "${C}/kpts")
sub kpts-l2 -N 4 -t 04:00:00 -J ft-r0-kchk -d "afterany:${A}" -o "${C}/kpts/jobs/%x-%j.out" \
  --export=ALL,GPUS_PER_FRAME=8,SHARD_BASE=0,SHARD_TOTAL=4 "${JL}" "${C}/kpts" > /dev/null
# Cutoff: element cells at 100/1200, element cells and two alloys at 140/1680; 1 GPU per frame.
sub ecut100 -N 1 -t 01:00:00 -J ft-r0-ecut -o "${C}/ecut100/jobs/%x-%j.out" \
  --export=ALL,GPUS_PER_FRAME=1 "${JL}" "${C}/ecut100" > /dev/null
B=$(sub ecut140-l1 -N 1 -t 06:00:00 -J ft-r0-ecut -o "${C}/ecut140/jobs/%x-%j.out" \
  --export=ALL,GPUS_PER_FRAME=1,ECUTWFC_RY=140,ECUTRHO_RY=1680 "${JL}" "${C}/ecut140")
sub ecut140-l2 -N 1 -t 04:00:00 -J ft-r0-ecut -d "afterany:${B}" -o "${C}/ecut140/jobs/%x-%j.out" \
  --export=ALL,GPUS_PER_FRAME=1,ECUTWFC_RY=140,ECUTRHO_RY=1680 "${JL}" "${C}/ecut140" > /dev/null
cat "${LOG}"
