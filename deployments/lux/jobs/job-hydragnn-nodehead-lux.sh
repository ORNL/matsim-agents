#!/bin/bash
#SBATCH -J hydragnn-nodehead
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# =============================================================================
# Continue a node-sum HydraGNN head (branch-7 backbone) on one Lux node, one variant per GPU, and
# evaluate each result for elasticity, phonons and QHA (scripts/diagnostics/mlip_physics_eval.py).
#
#   NODEHEAD_INIT=<model logdir> NODEHEAD_SUBSET=<subset dir> NODEHEAD_OUT=<dir> \
#   NODEHEAD_VARIANTS="name:stress_weight:supplement_repeat ..." \
#   NODEHEAD_SUPPLEMENT="a.extxyz b.extxyz" NODEHEAD_OFFSETS=offsets.json \
#   NODEHEAD_EVAL_CRYSTALS="W:bcc:3.184 Ta:bcc:3.319" NODEHEAD_REFERENCE=benchmarks/refractory_physics/pbe.yaml \
#     sbatch -A <account> deployments/lux/jobs/job-hydragnn-nodehead-lux.sh
#
# A variant with supplement_repeat 0 trains on the subset only. Optional: NODEHEAD_EPOCHS (60),
# NODEHEAD_LR (1e-4), NODEHEAD_BATCH (8), NODEHEAD_SEED (0), NODEHEAD_MAX_NEIGHBOURS (80),
# NODEHEAD_HEAD_ACTIVATION / NODEHEAD_BACKBONE_ACTIVATION (silu), NODEHEAD_EVAL_ARGS (extra
# mlip_physics_eval arguments), NODEHEAD_GATE ("W:bcc:3.165[:MAG]": extensivity gate and the subset's
# test-split errors; MAG nm|fm=M|afm=M is the gate's --magnetic state, e.g. "Cr:bcc:2.885:afm=0.8"), NODEHEAD_EVAL_INIT=1 (evaluate NODEHEAD_INIT itself with the same settings,
# as the baseline; the variant list may then be empty), NODEHEAD_QUALIFY_THRESHOLDS (pass/fail
# limits for scripts/diagnostics/mlip_qualification_gate.py; defaults to
# benchmarks/refractory_physics/gate.yaml when NODEHEAD_REFERENCE is pbe.yaml, empty disables).
# Results go to NODEHEAD_OUT/eval-<name>/ (physics-eval.json, qualification.json).
# The trainer saves only at the end: size the epochs to the wall time.
# =============================================================================
set -euo pipefail
REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[[ -f "${REPO}/pyproject.toml" ]] || { echo "run from the repository root" >&2; exit 2; }
cd "${REPO}"
INIT=${NODEHEAD_INIT:?set NODEHEAD_INIT to the model logdir to continue}
SUBSET=${NODEHEAD_SUBSET:?set NODEHEAD_SUBSET to the hydragnn_adios_subset output directory}
OUT=${NODEHEAD_OUT:?set NODEHEAD_OUT}
# The eval configs are written below OUT, so a relative logdir would resolve against them.
mkdir -p "${OUT}"
INIT="$(cd "${INIT}" && pwd)"; SUBSET="$(cd "${SUBSET}" && pwd)"; OUT="$(cd "${OUT}" && pwd)"
VARIANTS=${NODEHEAD_VARIANTS-}
CRYSTALS=${NODEHEAD_EVAL_CRYSTALS:?set NODEHEAD_EVAL_CRYSTALS, e.g. \"W:bcc:3.184\"}
SUPPLEMENT=${NODEHEAD_SUPPLEMENT:-}
OFFSETS=${NODEHEAD_OFFSETS:-}
REFERENCE=${NODEHEAD_REFERENCE:-}
EPOCHS=${NODEHEAD_EPOCHS:-60}; LR=${NODEHEAD_LR:-1e-4}; BATCH=${NODEHEAD_BATCH:-8}
SEED=${NODEHEAD_SEED:-0}; MAX_NEIGHBOURS=${NODEHEAD_MAX_NEIGHBOURS:-80}
HEAD_ACT=${NODEHEAD_HEAD_ACTIVATION:-silu}; BACKBONE_ACT=${NODEHEAD_BACKBONE_ACTIVATION:-silu}
read -r -a EVAL_EXTRA <<< "${NODEHEAD_EVAL_ARGS:-}"
GATE=${NODEHEAD_GATE:-}; EVAL_INIT=${NODEHEAD_EVAL_INIT:-0}
# The qualification limits are relative to PBE: by default they apply only with the PBE reference.
QUALIFY=${NODEHEAD_QUALIFY_THRESHOLDS-}
if [[ -z "${NODEHEAD_QUALIFY_THRESHOLDS+x}" && "${REFERENCE}" == *pbe.yaml ]]; then
  QUALIFY=benchmarks/refractory_physics/gate.yaml
fi
[[ -n "${VARIANTS}" || "${EVAL_INIT}" == 1 ]] || { echo "nothing to do: set NODEHEAD_VARIANTS" >&2; exit 2; }
mkdir -p "${OUT}"

source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
source "${REPO}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MIOPEN_USER_DB_PATH=/tmp/miopen-${SLURM_JOB_ID:-local}; mkdir -p "${MIOPEN_USER_DB_PATH}"
PY="${MATSIM_PY:-${REPO}/.venv/bin/python}"

echo "[Lux HydraGNN node-sum head] $(date) job ${SLURM_JOB_ID:-N/A} on $(hostname)"
echo "init ${INIT}  variants '${VARIANTS}'  epochs ${EPOCHS} lr ${LR}  eval_init ${EVAL_INIT}"

evaluate() {  # evaluate NAME LOGDIR: extensivity gate + subset test split, then the physics eval
  local name=$1 model=$2 dest=${OUT}/eval-$1
  mkdir -p "${dest}"
  printf 'mlip:\n  backend: hydragnn\n  logdir: %s\n  device: cpu\n  precision: fp64\n  max_neighbours: %s\n' \
    "${model}" "${MAX_NEIGHBOURS}" > "${dest}/mlip-eval.yaml"
  if [[ -n "${GATE}" ]]; then
    local gel glat ga gmag
    IFS=: read -r gel glat ga gmag <<< "${GATE}"
    srun -N 1 -n 1 -c 8 --gpus=0 --exact \
      "${PY}" scripts/diagnostics/hydragnn_extensivity_gate.py --mlip-config "${dest}/mlip-eval.yaml" \
        --element "${gel}" --lattice "${glat}" --a "${ga}" ${gmag:+--magnetic "${gmag}"} \
        --test-split "${SUBSET}/testset.extxyz" --out "${dest}/extensivity-gate.json" \
        > "${dest}/gate.log" 2>&1 || return 1
  fi
  local cargs=() ref=()
  for c in ${CRYSTALS}; do cargs+=(--crystal "${c}"); done
  [[ -n "${REFERENCE}" ]] && ref=(--reference "${REFERENCE}")
  srun -N 1 -n 1 -c 8 --gpus=0 --exact \
    "${PY}" scripts/diagnostics/mlip_physics_eval.py --mlip-config "${dest}/mlip-eval.yaml" \
      "${cargs[@]}" "${ref[@]}" --out "${dest}/physics-eval.json" "${EVAL_EXTRA[@]}" \
      > "${dest}/eval.log" 2>&1 || return 1
  [[ -n "${QUALIFY}" ]] || return 0
  local ext=()
  [[ -f "${dest}/extensivity-gate.json" ]] && ext=(--extensivity "${dest}/extensivity-gate.json")
  # A model that is not qualified is a result, not a job failure.
  if "${PY}" scripts/diagnostics/mlip_qualification_gate.py --physics-eval "${dest}/physics-eval.json" \
      "${ext[@]}" --thresholds "${QUALIFY}" --out "${dest}/qualification.json" \
      > "${dest}/qualification.log" 2>&1; then
    echo "${name}: QUALIFIED"
  else
    echo "${name}: NOT QUALIFIED (see ${dest}/qualification.log)"
  fi
}

variant() {  # variant NAME STRESS_WEIGHT REPEAT
  local name=$1 sw=$2 rep=$3 model=${OUT}/model-$1
  local supp=()
  if (( rep > 0 )); then
    [[ -n "${SUPPLEMENT}" && -n "${OFFSETS}" ]] || { echo "${name}: needs NODEHEAD_SUPPLEMENT and NODEHEAD_OFFSETS"; return 2; }
    for f in ${SUPPLEMENT}; do supp+=(--supplement-dataset "${f}"); done
    supp+=(--supplement-offsets "${OFFSETS}" --supplement-repeat "${rep}")
  fi
  srun -N 1 -n 1 -c 8 --gpus-per-task=1 --exact \
    "${PY}" -m matsim_agents.backends.mlip.training.finetune_hydragnn_newhead \
      --dataset "${SUBSET}/trainset.extxyz" --validation-dataset "${SUBSET}/valset.extxyz" \
      --energy-labels pretraining --readout node_sum --strategy unfrozen \
      --max-neighbours "${MAX_NEIGHBOURS}" \
      --head-activation "${HEAD_ACT}" --backbone-activation "${BACKBONE_ACT}" \
      --gfm-logdir "${INIT}" --output-dir "${model}" \
      --epochs "${EPOCHS}" --lr "${LR}" --batch-size "${BATCH}" --seed "${SEED}" \
      --stress-weight "${sw}" "${supp[@]}" > "${OUT}/train-${name}.log" 2>&1 || return 1
  evaluate "${name}" "${model}"
}

declare -A PIDS=()
if [[ "${EVAL_INIT}" == 1 ]]; then
  evaluate init "${INIT}" &
  PIDS[init]=$!
fi
for v in ${VARIANTS}; do
  IFS=: read -r name sw rep <<< "${v}"
  variant "${name}" "${sw}" "${rep}" &
  PIDS[${name}]=$!
done
status=0
for name in "${!PIDS[@]}"; do
  if wait "${PIDS[${name}]}"; then echo "[$(date)] ${name}: done"; else echo "[$(date)] ${name}: FAILED"; status=1; fi
done
exit "${status}"
