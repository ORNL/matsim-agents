#!/bin/bash
# Kept as the record of the round-0 submission that ran on Lux (see docs/hydragnn-finetune-dataset-protocol.md,
# section 5, Run record). Paths, account and job worktree are those of that run; do not re-run it as is.
# Round 0 at the owner's settings of 2026-12-05: 6x6x6 on the 54-site cells (check frame 8x8x8),
# 180/2160 Ry, MV 0.010 Ry, conv_thr 1e-9, electron_maxstep 300. Supersedes the 4x4x4, 100/1200
# round in ../hydragnn-finetune-WTaCrVHfMo-k444/round-0 (held jobs 462488-462539, cancelled).
# Job worktree matsim-agents-round0-k666, detached at bc1a8f58 (upstream main after #144).
# No smoke dependency: the smoke tests (462355, 462487) passed and are not re-run.
#
# Layout: 8 GPUs per frame (k-point pools), 16 threads per rank, one frame per node at a time.
#   labels: 128 node shards in 16 groups of 8 nodes, each a chain of 6 links of 24 h
#           (TimeMin 4 h, so links can start before reservation ces-dec8; a shortened link
#           stops at its QE checkpoint and the next link resumes it);
#   0-I relaxations: 15 nodes, one vc-relax per node, 4 links after label links 2-5;
#   8x8x8 check frame: 1 node, chain of 2 links.
# Job ids are appended to round-0/jobs/submitted.tsv.
set -euo pipefail
REPO=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents-round0-k666
R=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/round-0
export PSEUDO_DIR=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/pslibrary-1.0.0-pbe-paw
export GPUS_PER_FRAME=8 GPU_THREADS=16
JL="${REPO}/deployments/lux/jobs/job-finetune-round-lux.sh"
LOG="${R}/jobs/submitted.tsv"
cd "${REPO}"
[[ "$(git rev-parse --short=8 HEAD)" == "bc1a8f58" ]] || { echo "job worktree moved" >&2; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "job worktree dirty" >&2; exit 1; }
mkdir -p "${R}/jobs"
sub() { local what=$1; shift; local id; id=$(sbatch --parsable -A lrn130 --time-min=04:00:00 "$@")
  id=${id%%;*}; printf '%s\t%s\t%s\n' "${id}" "${what}" "$*" >> "${LOG}"; echo "${id}"; }
echo "# submission at $(git rev-parse HEAD) $(date -Is)" >> "${LOG}"
declare -A LINK
for g in $(seq 0 15); do
  dep=""
  for l in 1 2 3 4 5 6; do
    dep=$(sub "label-g${g}-l${l}" -N 8 -J "ft-r0k6-g${g}" ${dep:+-d afterany:${dep}} \
      -o "${R}/jobs/%x-%j.out" --export=ALL,SHARD_BASE=$((g * 8)),SHARD_TOTAL=128 "${JL}" "${R}")
    LINK[$g,$l]=${dep}
  done
done
# 0-I needs the eq labels of its SQS (relax prints "waiting" for any not yet labelled): relax
# link j starts after label link j+1 of every group and after the previous relax link.
prev=""
for j in 1 2 3 4; do
  ids=""; for g in $(seq 0 15); do ids+=":${LINK[$g,$((j + 1))]}"; done
  prev=$(sub "relax-l${j}" -N 15 -J ft-r0k6-relax -d "afterany${ids}${prev:+:${prev}}" \
    -o "${R}/jobs/%x-%j.out" --export=ALL,MODE=relax,SHARD_BASE=0,SHARD_TOTAL=15 "${JL}" "${R}")
done
dep=""
for l in 1 2; do
  dep=$(sub "check-k888-l${l}" -N 1 -J ft-r0k6-k888 ${dep:+-d afterany:${dep}} \
    -o "${R}/jobs/%x-%j.out" --export=ALL,STRUCTURES=${R}/pilot-checks.extxyz "${JL}" "${R}")
done
tail -n 3 "${LOG}"
