#!/bin/bash
# Kept as the record of the round-0 submission that ran on Lux (see docs/hydragnn-finetune-dataset-protocol.md,
# section 5, Run record). Paths, account and job worktree are those of that run; do not re-run it as is.
# Move round 0's pending links onto engine 5e43e110 (FM collapse stop: a ferromagnetic start whose
# |total magnetization| stays <= 0.1 muB/cell for 20 SCF iterations from iteration 40 on is stopped and gives no
# label; existing unconverged FM results that show the collapse are marked, not rerun; the 0-I relaxation does
# not wait for them). Keeps the running link of every group. The pristine pw.in and the settings fingerprint are
# unchanged (844b89dc -> 5e43e110; fm_collapse is not part of the fingerprint).
# Cancels only the PENDING label links 2-6 and relax links 1-4 listed in round-0/jobs/submitted.tsv, then
# resubmits the same chain shape (same nodes, time, env, afterany) from the job worktree
# matsim-agents-round0-fm, detached at 5e43e110 and never edited.
# Usage: resubmit-round0-fmstop.sh [--go]   (without --go: print the plan only)
set -euo pipefail
GO=${1:-}
REPO=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents-round0-fm
R=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/round-0
export PSEUDO_DIR=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/pslibrary-1.0.0-pbe-paw
export GPUS_PER_FRAME=8 GPU_THREADS=16
JL="${REPO}/deployments/lux/jobs/job-finetune-round-lux.sh"
LOG="${R}/jobs/submitted.tsv"
cd "${REPO}"
[[ "$(git rev-parse --short=8 HEAD)" == "5e43e110" ]] || { echo "job worktree moved" >&2; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "job worktree dirty" >&2; exit 1; }
[[ -x "${REPO}/.venv/bin/python" && -x "${REPO}/external/quantum-espresso/lux/release/develop_omp5-gpu-47ac73d3/bin/pw.x" ]] \
  || { echo "venv or pw.x missing in job worktree" >&2; exit 1; }
state() { squeue -h -j "$1" -o %T 2>/dev/null || true; }
id_of() { awk -F'\t' -v w="$1" '$2==w{id=$1} END{print id}' "${LOG}"; }   # latest submission of a link
declare -A RUN
cancel=()
for g in $(seq 0 15); do
  for l in 1 2 3 4 5 6; do
    id=$(id_of "label-g${g}-l${l}"); s=$(state "${id}")
    case "${s}" in
      RUNNING) RUN[$g]=${l}:${id} ;;
      PENDING) cancel+=("${id}") ;;
    esac
  done
  [[ -n "${RUN[$g]:-}" ]] || { echo "group ${g}: no running link, stopping" >&2; exit 1; }
done
for j in 1 2 3 4; do id=$(id_of "relax-l${j}"); [[ "$(state "${id}")" == PENDING ]] && cancel+=("${id}"); done
for g in $(seq 0 15); do echo "group ${g}: keep running link ${RUN[$g]}"; done
echo "cancel ${#cancel[@]} pending: ${cancel[*]}"
[[ "${GO}" == "--go" ]] || { echo "(plan only; pass --go to cancel and resubmit)"; exit 0; }

scancel "${cancel[@]}"
sub() { local what=$1; shift; local id; id=$(sbatch --parsable -A lrn130 --time-min=04:00:00 "$@")
  id=${id%%;*}; printf '%s\t%s\t%s\n' "${id}" "${what}" "$*" >> "${LOG}"; echo "${id}"; }
echo "# resubmission (FM collapse stop) at $(git rev-parse HEAD) $(date -Is); kept running: ${RUN[*]}; cancelled: ${cancel[*]}" >> "${LOG}"
declare -A LINK
for g in $(seq 0 15); do
  l0=${RUN[$g]%%:*}; dep=${RUN[$g]##*:}; LINK[$g,$l0]=${dep}
  for l in $(seq $((l0 + 1)) 6); do
    dep=$(sub "label-g${g}-l${l}" -N 8 -J "ft-r0k6-g${g}" -d afterany:${dep} \
      -o "${R}/jobs/%x-%j.out" --export=ALL,SHARD_BASE=$((g * 8)),SHARD_TOTAL=128 "${JL}" "${R}")
    LINK[$g,$l]=${dep}
  done
done
# Relax link j after label link j+1 of every group and after the previous relax link (as submit-round0.sh).
prev=""
for j in 1 2 3 4; do
  ids=""; for g in $(seq 0 15); do ids+=":${LINK[$g,$((j + 1))]}"; done
  prev=$(sub "relax-l${j}" -N 15 -J ft-r0k6-relax -d "afterany${ids}${prev:+:${prev}}" \
    -o "${R}/jobs/%x-%j.out" --export=ALL,MODE=relax,SHARD_BASE=0,SHARD_TOTAL=15 "${JL}" "${R}")
done
tail -n 3 "${LOG}"
