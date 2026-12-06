#!/bin/bash
# Second batch of round-0 checks (user-approved 2026-12-05). Structures: build_checks2.py.
# Same worktree, job script and QE settings as submit-checks.sh (d993d883); only the cutoff or the
# smearing changes. Each set gets a continuation job (afterany) that resumes QE checkpoints;
# it exits within minutes if every frame has finished. Job ids are appended to submitted.tsv.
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
# pair <name> <set> <gpus/frame> <t1> <t2> <extra env>: first job plus an afterany continuation.
pair() { local name=$1 set=$2 g=$3 t1=$4 t2=$5 env=$6 a
  a=$(sub "${name}-l1" -N 1 -t "${t1}" -J "ft-r0-${name}" -o "${C}/${set}/jobs/%x-%j.out" \
    --export="ALL,GPUS_PER_FRAME=${g},${env}" "${JL}" "${C}/${set}")
  sub "${name}-l2" -N 1 -t "${t2}" -J "ft-r0-${name}" -d "afterany:${a}" \
    -o "${C}/${set}/jobs/%x-%j.out" --export="ALL,GPUS_PER_FRAME=${g},${env}" "${JL}" "${C}/${set}" \
    > /dev/null; }
echo "# batch 2 at $(git rev-parse HEAD) $(date -Is)" >> "${LOG}"
E180="ECUTWFC_RY=180,ECUTRHO_RY=2160"
pair ecut180 ecut180 1 06:00:00 04:00:00 "${E180}"
pair ecut180a ecut180-alloy 8 06:00:00 04:00:00 "${E180}"
pair smear005 smear0005 1 03:00:00 02:00:00 "DEGAUSS_RY=0.005"
pair smear020 smear0020 1 03:00:00 02:00:00 "DEGAUSS_RY=0.02"
pair smear005c smear0005-cr54 8 04:00:00 03:00:00 "DEGAUSS_RY=0.005"
pair smear020c smear0020-cr54 8 04:00:00 03:00:00 "DEGAUSS_RY=0.02"
tail -n 13 "${LOG}"
