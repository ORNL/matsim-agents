#!/bin/bash
#SBATCH -J hydragnn-formation-ft
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# =============================================================================
# Fine-tune HydraGNN branch-7 on campaign QE labels (formation energies, forces, stress, and
# optionally the DFT moments as inputs) on one Lux node, one variant per GPU, then evaluate each
# result for elasticity, phonons and QHA against the PBE literature and the campaign's own QE.
#
#   FT_DATA=<finetune_training_set.py output> FT_INIT=<GFM or model logdir> FT_OUT=<dir> \
#   FT_VARIANTS="name:stress_weight:magnetic ..." FT_MAGNETIC_ELEMENTS="Cr" \
#     sbatch -A <account> deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh
#
# FT_DATA holds train.extxyz, validation.extxyz (optional), references/manifest.json,
# physics-reference.yaml and eval-crystals.txt (scripts/datasets/finetune_training_set.py build).
# A variant with magnetic 1 adds the moment inputs (--magnetic-cutoff FT_MAGNETIC_CUTOFF,
# --magnetic-elements FT_MAGNETIC_ELEMENTS); with 0 it trains the same data without them, as the
# control. With magnetic 2 it also trains the moment-size head (--magnetic-moment-head): the
# model takes only moment directions and predicts the sizes from the local environment, the
# multi-task approach of Lupo Pasini et al., Mach. Learn.: Sci. Technol. 3, 025007 (2022),
# doi:10.1088/2632-2153/ac6a51 (see docs/hydragnn-finetune-dataset-protocol.md). FT_MOMENT_WEIGHT
# (1.0) weights its loss and FT_MAGNETIC_SIGN_THRESHOLD (0.1 muB) sets which DFT moments keep a
# direction. Magnetic 2 also predicts the moments induced on every site without a direction
# (--magnetic-induced-moments, any element), trained on their DFT moments, so the surrogate
# reproduces the DFT moments everywhere. With magnetic 1, training refuses a frame whose moment
# on an element outside FT_MAGNETIC_ELEMENTS exceeds the induced tolerance (0.5 muB).
#
# FT_CONTROL_INIT: the initializer of magnetic-0 variants (default FT_INIT). A fine-tune that
# omits the magnetic flags inherits the initializer's moment inputs and moment-size head, so a
# magnetic-0 control started from a magnetic model would be magnetic: the job refuses that, and a
# later round sets FT_CONTROL_INIT to the previous non-magnetic control (or the GFM).
#
# Optional: FT_READOUT (node_sum: extensive, needed for E(V), stress and phonons; graph keeps
# branch-7's pretrained graph head), FT_STRATEGY (unfrozen), FT_EPOCHS (150), FT_LR (3e-5:
# at 1e-4 the unfrozen SiLU node-sum fine-tune diverged on round 0 and kept its epoch 1),
# FT_BATCH (8), FT_SEED (0), FT_MAX_NEIGHBOURS (80), FT_HEAD_ACTIVATION / FT_BACKBONE_ACTIVATION
# (silu), FT_MAGNETIC_CUTOFF (4.5 A: the first three shells of BCC Cr, 2.5, 2.9 and 4.1 A),
# FT_EVAL_CRYSTALS (default FT_DATA/eval-crystals.txt), FT_EVAL_ARGS (extra mlip_physics_eval
# arguments), FT_EVAL_INIT=1 (evaluate FT_INIT too, as the baseline), FT_DRY_RUN=1 (one forward
# and loss per variant, no evaluation: checks data, moments and model before a long run).
# FT_ENERGY_WEIGHT / FT_FORCE_WEIGHT / FT_WARMUP_FRAC / FT_EARLY_STOPPING_PATIENCE (0: off) /
# FT_EARLY_STOPPING_MIN_DELTA / FT_PLATEAU_FACTOR / FT_PLATEAU_PATIENCE: passed to the trainer only
# when set (unset = trainer default: warmup then ReduceLROnPlateau, early stop after 12 flat epochs).
# FT_SKIP_EVAL=1: no per-variant physics evaluation (packed HPO or ensemble runs qualify the chosen model later).
# Restart: every variant keeps an epoch checkpoint (MODEL/train-checkpoint.pt). Re-submitting the same command resumes
# interrupted variants and skips finished ones. FT_REQUEUE=N (default 0): when Slurm warns 5 min before the wall time,
# the job requeues itself, up to N times, and the restart continues from the checkpoints.
# FT_VARIANT_ENV_DIR: per-variant settings. Before training variant NAME the job sources DIR/NAME.env in a subshell,
# so each variant (one GPU) can have its own FT_DATA, FT_SEED, FT_LR, FT_EPOCHS, FT_BATCH, loss weights and
# FT_MOMENT_WEIGHT: ensemble members (own bootstrap set and seed) and HPO trials (own settings) share one node.
# An evaluated variant uses its own FT_DATA/physics-reference.yaml and FT_EVAL_CRYSTALS (default FT_DATA/eval-crystals.txt);
# a variant env may also set FT_SKIP_EVAL or FT_DRY_RUN. All are checked before any training starts.
# The magnetic thresholds (benchmarks/refractory_physics/gate-magnetic.yaml) apply to magnetic
# variants and gate.yaml to the others; both against pbe.yaml. Results go to
# FT_OUT/eval-<name>/ (physics-eval.json, qualification.json).
# FT_EPOCHS is a ceiling: the trainer stops early once the validation loss is flat.
# =============================================================================
set -euo pipefail
REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# Wall-time warning (USR1, 5 min before the limit): requeue if allowed; the restart resumes from the checkpoints.
on_walltime() {
  local done="${SLURM_RESTART_COUNT:-0}" max="${FT_REQUEUE:-0}"
  if [[ -n "${SLURM_JOB_ID:-}" && "${done}" -lt "${max}" ]]; then
    echo "[$(date)] wall time near: requeueing (restart $(( done + 1 )) of ${max})"
    scontrol requeue "${SLURM_JOB_ID}"
  else
    echo "[$(date)] wall time near: not requeued (FT_REQUEUE=${max}, restarts so far ${done}); re-submit to resume"
  fi
}
trap on_walltime USR1
[[ -f "${REPO}/pyproject.toml" ]] || { echo "run from the repository root" >&2; exit 2; }
cd "${REPO}"
DATA=${FT_DATA:?set FT_DATA to the finetune_training_set.py output directory}
INIT=${FT_INIT:?set FT_INIT to the GFM or model logdir to start from}
CONTROL_INIT=${FT_CONTROL_INIT:-${INIT}}
OUT=${FT_OUT:?set FT_OUT}
VARIANTS=${FT_VARIANTS-}
MAG_ELEMENTS=${FT_MAGNETIC_ELEMENTS-}
MAG_CUTOFF=${FT_MAGNETIC_CUTOFF:-4.5}
MOMENT_WEIGHT=${FT_MOMENT_WEIGHT:-1.0}; SIGN_THRESHOLD=${FT_MAGNETIC_SIGN_THRESHOLD:-0.1}
READOUT=${FT_READOUT:-node_sum}; STRATEGY=${FT_STRATEGY:-unfrozen}
EPOCHS=${FT_EPOCHS:-150}; LR=${FT_LR:-3e-5}; BATCH=${FT_BATCH:-8}
SEED=${FT_SEED:-0}; MAX_NEIGHBOURS=${FT_MAX_NEIGHBOURS:-80}
HEAD_ACT=${FT_HEAD_ACTIVATION:-silu}; BACKBONE_ACT=${FT_BACKBONE_ACTIVATION:-silu}
CRYSTALS_FILE=${FT_EVAL_CRYSTALS:-${DATA}/eval-crystals.txt}
read -r -a EVAL_EXTRA <<< "${FT_EVAL_ARGS:-}"
EVAL_INIT=${FT_EVAL_INIT:-0}; DRY_RUN=${FT_DRY_RUN:-0}
PBE=benchmarks/refractory_physics/pbe.yaml
for f in train.extxyz references/manifest.json physics-reference.yaml; do
  [[ -f "${DATA}/${f}" ]] || { echo "missing ${DATA}/${f}" >&2; exit 2; }
done
[[ -f "${CRYSTALS_FILE}" ]] || { echo "missing ${CRYSTALS_FILE}" >&2; exit 2; }
[[ -n "${VARIANTS}" || "${EVAL_INIT}" == 1 ]] || { echo "nothing to do: set FT_VARIANTS" >&2; exit 2; }
HAS_CONTROL=0
for v in ${VARIANTS}; do
  IFS=: read -r vname _ mag <<< "${v}"
  [[ "${mag}" == 0 || "${mag}" == 1 || "${mag}" == 2 ]] || {
    echo "variant ${v}: magnetic must be 0, 1 or 2" >&2; exit 2; }
  [[ "${mag}" == 0 ]] && HAS_CONTROL=1
  if [[ "${mag}" != 0 && -z "${MAG_ELEMENTS}" ]]; then
    echo "variant ${v} is magnetic: set FT_MAGNETIC_ELEMENTS" >&2; exit 2
  fi
  vdata=${DATA} vcrystals=${CRYSTALS_FILE} veval=1
  [[ "${DRY_RUN}" == 1 || "${FT_SKIP_EVAL:-0}" == 1 ]] && veval=0
  if [[ -n "${FT_VARIANT_ENV_DIR:-}" ]]; then
    [[ -f "${FT_VARIANT_ENV_DIR}/${vname}.env" ]] || { echo "missing ${FT_VARIANT_ENV_DIR}/${vname}.env" >&2; exit 2; }
    # The variant's own data, crystal list and evaluation switch, exactly as variant() will resolve them.
    # shellcheck disable=SC1090
    IFS=$'\t' read -r vdata vcrystals veval < <( source "${FT_VARIANT_ENV_DIR}/${vname}.env"
      e=1; [[ "${FT_DRY_RUN:-${DRY_RUN}}" == 1 || "${FT_SKIP_EVAL:-0}" == 1 ]] && e=0
      printf '%s\t%s\t%s\n' "${FT_DATA}" "${FT_EVAL_CRYSTALS:-${FT_DATA}/eval-crystals.txt}" "${e}" )
    for f in train.extxyz references/manifest.json; do
      [[ -f "${vdata}/${f}" ]] || { echo "variant ${vname}: missing ${vdata}/${f}" >&2; exit 2; }
    done
  fi
  # A variant that is evaluated needs its reference and crystal list before any training starts.
  if [[ "${veval}" == 1 ]]; then
    for f in "${vdata}/physics-reference.yaml" "${vcrystals}"; do
      [[ -f "${f}" ]] || { echo "variant ${vname}: missing ${f} (needed for its evaluation; FT_SKIP_EVAL=1 skips it)" >&2; exit 2; }
    done
  fi
  # The moment head needs collapsed FM/AFM starts kept as separate samples (build --moment-head).
  if [[ "${mag}" == 2 ]] && ! grep -q '"moment_head": true' "${vdata}/summary.json" 2>/dev/null; then
    echo "variant ${v}: ${vdata} was not built with finetune_training_set.py build --moment-head" >&2
    exit 2
  fi
done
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

# A magnetic-0 control must not inherit moment inputs: the GFM (no newhead.json) and a
# non-magnetic fine-tune ("magnetic_features": null) pass; unreadable metadata is its own error.
if [[ "${HAS_CONTROL}" == 1 ]]; then
  rc=0
  "${PY}" -c 'import sys
from matsim_agents.backends.mlip.hydragnn_newhead import initializer_magnetic
sys.exit(3 if initializer_magnetic(sys.argv[1]) is not None else 0)' "${CONTROL_INIT}" || rc=$?
  if [[ "${rc}" == 3 ]]; then
    echo "magnetic-0 variants would inherit the moment inputs of ${CONTROL_INIT}; set FT_CONTROL_INIT to a non-magnetic model or the GFM" >&2
    exit 2
  elif [[ "${rc}" != 0 ]]; then
    echo "cannot read the magnetic metadata of FT_CONTROL_INIT=${CONTROL_INIT} (see the error above)" >&2
    exit 2
  fi
fi

echo "[Lux HydraGNN formation fine-tune] $(date) job ${SLURM_JOB_ID:-N/A} on $(hostname)"
echo "data ${DATA}  init ${INIT}  control init ${CONTROL_INIT}  variants '${VARIANTS}'  readout ${READOUT}  epochs ${EPOCHS}"
echo "magnetic elements '${MAG_ELEMENTS}'  cutoff ${MAG_CUTOFF}  moment weight ${MOMENT_WEIGHT}  dry_run ${DRY_RUN}"

evaluate() {  # evaluate NAME LOGDIR MAGNETIC
  local name=$1 model=$2 mag=$3 dest=${OUT}/eval-$1
  mkdir -p "${dest}"
  printf 'mlip:\n  backend: hydragnn\n  logdir: %s\n  device: cpu\n  precision: fp64\n  max_neighbours: %s\n' \
    "${model}" "${MAX_NEIGHBOURS}" > "${dest}/mlip-eval.yaml"
  local cargs=()
  while read -r c; do [[ -n "${c}" ]] && cargs+=(--crystal "${c}"); done < "${CRYSTALS_FILE}"
  srun -N 1 -n 1 -c 8 --gpus=0 --mem=128G --exact \
    "${PY}" scripts/diagnostics/mlip_physics_eval.py --mlip-config "${dest}/mlip-eval.yaml" \
      "${cargs[@]}" --reference "${PBE}" --reference "${DATA}/physics-reference.yaml" \
      --out "${dest}/physics-eval.json" "${EVAL_EXTRA[@]}" > "${dest}/eval.log" 2>&1 || return 1
  local limits=benchmarks/refractory_physics/gate.yaml
  [[ "${mag}" != 0 ]] && limits=benchmarks/refractory_physics/gate-magnetic.yaml
  # A model that is not qualified is a result, not a job failure.
  if "${PY}" scripts/diagnostics/mlip_qualification_gate.py --physics-eval "${dest}/physics-eval.json" \
      --thresholds "${limits}" --out "${dest}/qualification.json" \
      > "${dest}/qualification.log" 2>&1; then
    echo "${name}: QUALIFIED (${limits##*/})"
  else
    echo "${name}: NOT QUALIFIED (${limits##*/}; see ${dest}/qualification.log)"
  fi
}

variant() {  # variant NAME STRESS_WEIGHT MAGNETIC
  local name=$1 sw=$2 mag=$3 model=${OUT}/model-$1 init=${INIT}
  if [[ -n "${FT_VARIANT_ENV_DIR:-}" ]]; then
    # shellcheck disable=SC1090
    source "${FT_VARIANT_ENV_DIR}/${name}.env"
    DATA=${FT_DATA}; SEED=${FT_SEED:-${SEED}}; LR=${FT_LR:-${LR}}; EPOCHS=${FT_EPOCHS:-${EPOCHS}}
    BATCH=${FT_BATCH:-${BATCH}}; MOMENT_WEIGHT=${FT_MOMENT_WEIGHT:-${MOMENT_WEIGHT}}
    CRYSTALS_FILE=${FT_EVAL_CRYSTALS:-${DATA}/eval-crystals.txt}; DRY_RUN=${FT_DRY_RUN:-${DRY_RUN}}
  fi
  [[ "${mag}" == 0 ]] && init=${CONTROL_INIT}
  local extra=()
  [[ -n "${FT_ENERGY_WEIGHT:-}" ]] && extra+=(--energy-weight "${FT_ENERGY_WEIGHT}")
  [[ -n "${FT_FORCE_WEIGHT:-}" ]] && extra+=(--force-weight "${FT_FORCE_WEIGHT}")
  [[ -n "${FT_WARMUP_FRAC:-}" ]] && extra+=(--warmup-frac "${FT_WARMUP_FRAC}")
  [[ -n "${FT_EARLY_STOPPING_PATIENCE:-}" ]] && extra+=(--early-stopping-patience "${FT_EARLY_STOPPING_PATIENCE}")
  [[ -n "${FT_EARLY_STOPPING_MIN_DELTA:-}" ]] && extra+=(--early-stopping-min-delta "${FT_EARLY_STOPPING_MIN_DELTA}")
  [[ -n "${FT_PLATEAU_FACTOR:-}" ]] && extra+=(--plateau-factor "${FT_PLATEAU_FACTOR}")
  [[ -n "${FT_PLATEAU_PATIENCE:-}" ]] && extra+=(--plateau-patience "${FT_PLATEAU_PATIENCE}")
  [[ -f "${DATA}/validation.extxyz" ]] && extra+=(--validation-dataset "${DATA}/validation.extxyz")
  if [[ "${mag}" != 0 ]]; then
    read -r -a elements <<< "${MAG_ELEMENTS}"
    extra+=(--magnetic-cutoff "${MAG_CUTOFF}" --magnetic-elements "${elements[@]}")
  fi
  [[ "${mag}" == 2 ]] && extra+=(--magnetic-moment-head --magnetic-induced-moments \
    --magnetic-sign-threshold "${SIGN_THRESHOLD}" --moment-size-weight "${MOMENT_WEIGHT}")
  [[ "${DRY_RUN}" == 1 ]] && extra+=(--dry-run)
  # Restart: a finished variant (saved model, no epoch checkpoint) is not retrained; an interrupted one resumes.
  if [[ "${DRY_RUN}" != 1 && -f "${model}/${FT_CHECKPOINT_NAME:-ft_model.pk}" && ! -f "${model}/train-checkpoint.pt" ]]; then
    echo "[$(date)] ${name}: model already trained (${model}); skipping training" >> "${OUT}/train-${name}.log"
  else
  [[ -f "${model}/train-checkpoint.pt" ]] && echo "[$(date)] ${name}: resuming from ${model}/train-checkpoint.pt" >> "${OUT}/train-${name}.log"
  # Without a per-step GPU count and --mem the first step holds the whole node and variants run one by one.
  srun -N 1 -n 1 -c 8 --gpus-per-node=1 --gpus-per-task=1 --mem=128G --exact \
    "${PY}" -m matsim_agents.backends.mlip.training.finetune_hydragnn_newhead \
      --dataset "${DATA}/train.extxyz" \
      --elemental-reference-manifest "${DATA}/references/manifest.json" \
      --energy-labels formation --readout "${READOUT}" --strategy "${STRATEGY}" \
      --max-neighbours "${MAX_NEIGHBOURS}" \
      --head-activation "${HEAD_ACT}" --backbone-activation "${BACKBONE_ACT}" \
      --gfm-logdir "${init}" --output-dir "${model}" --checkpoint-name "${FT_CHECKPOINT_NAME:-ft_model.pk}" \
      --epochs "${EPOCHS}" --lr "${LR}" --batch-size "${BATCH}" --seed "${SEED}" \
      --stress-weight "${sw}" "${extra[@]}" >> "${OUT}/train-${name}.log" 2>&1 || return 1
  fi
  [[ "${DRY_RUN}" == 1 || "${FT_SKIP_EVAL:-0}" == 1 ]] && return 0
  [[ -f "${OUT}/eval-${name}/qualification.json" ]] && return 0  # evaluated before a restart
  evaluate "${name}" "${model}" "${mag}"
}

declare -A PIDS=()
if [[ "${EVAL_INIT}" == 1 && "${DRY_RUN}" != 1 ]]; then
  evaluate init "${INIT}" 0 &
  PIDS[init]=$!
fi
for v in ${VARIANTS}; do
  IFS=: read -r name sw mag <<< "${v}"
  ( variant "${name}" "${sw}" "${mag}" ) &
  PIDS[${name}]=$!
done
status=0
for name in "${!PIDS[@]}"; do
  # A trapped signal interrupts wait (rc > 128) while the variant keeps running: wait again until it exits.
  while :; do
    rc=0; wait "${PIDS[${name}]}" || rc=$?
    (( rc > 128 )) && kill -0 "${PIDS[${name}]}" 2>/dev/null && continue
    break
  done
  if [[ "${rc}" == 0 ]]; then echo "[$(date)] ${name}: done"; else echo "[$(date)] ${name}: FAILED (rc ${rc})"; status=1; fi
done
exit "${status}"
