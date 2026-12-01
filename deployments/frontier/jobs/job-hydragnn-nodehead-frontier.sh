#!/bin/bash
#SBATCH -J hydragnn-nodehead
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH -q debug
# ---------------------------------------------------------------------------
# matsim-agents: extensive (node-sum) energy head on the HydraGNN branch-7 (OMat24) backbone,
# trained on an element subset of the OMat24 pretraining data on its own labels, then the
# extensivity gate (E/atom independent of supercell size, zero forces on perfect lattices).
#
#   PROJECT_ROOT=$PWD NODEHEAD_DATASET=/path/to/OMat24-v2.bp NODEHEAD_ELEMENTS="W Ta" NODEHEAD_GATE_ELEMENT=W NODEHEAD_GATE_LATTICE=bcc \
#     NODEHEAD_GATE_A=3.165 sbatch -A <account> deployments/frontier/jobs/job-hydragnn-nodehead-frontier.sh
#
# Optional: NODEHEAD_OUT, NODEHEAD_BATCH, NODEHEAD_LAYERS,
# NODEHEAD_MAX_NEIGHBOURS, NODEHEAD_SEED, and NODEHEAD_STRATEGIES ("frozen", "unfrozen" or
# "frozen unfrozen"). Each strategy trains concurrently on its own GCD into
# NODEHEAD_OUT/model-<strategy>, with NODEHEAD_EPOCHS_<strategy> and NODEHEAD_LR_<strategy>.
# NODEHEAD_WARMSTART_EPOCHS/NODEHEAD_WARMSTART_LR (optional): after the strategies, continue the
# frozen model unfrozen into NODEHEAD_OUT/model-warmstart (needs "frozen" in the strategies).
# NODEHEAD_TAG (optional) is appended to every model directory name.
# NODEHEAD_HEAD_ACTIVATION / NODEHEAD_BACKBONE_ACTIVATION: "pretrained" (default, the GFM's
# ReLU) or "silu", for the new head and after each message-passing layer. A SiLU backbone no
# longer matches its pretrained weights: pair it with the unfrozen warm start.
#   SiLU head only:      NODEHEAD_HEAD_ACTIVATION=silu NODEHEAD_TAG=-silu-head
#   SiLU head+backbone:  NODEHEAD_HEAD_ACTIVATION=silu NODEHEAD_BACKBONE_ACTIVATION=silu \
#                        NODEHEAD_WARMSTART_EPOCHS=200 NODEHEAD_WARMSTART_LR=1e-4 NODEHEAD_TAG=-silu-all
# The trainer saves only at the end: size the epochs to finish inside the wall time.
# NODEHEAD_OUT/subset is shared: the extractor takes a lock, reuses a finished subset of the
# same dataset and elements, and refuses one with different elements.
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
[[ ! -f "${REPO}/pyproject.toml" ]] && REPO=${PROJECT_ROOT:?export PROJECT_ROOT}
PROJ="$(dirname "${REPO}")"
VENV=$REPO/.venv
source "$REPO/deployments/common/hydragnn-env.sh"

ELEMENTS=${NODEHEAD_ELEMENTS:?set NODEHEAD_ELEMENTS, e.g. "W Ta"}
GATE_ELEMENT=${NODEHEAD_GATE_ELEMENT:?set NODEHEAD_GATE_ELEMENT}
GATE_LATTICE=${NODEHEAD_GATE_LATTICE:?set NODEHEAD_GATE_LATTICE}
GATE_A=${NODEHEAD_GATE_A:?set NODEHEAD_GATE_A}
DATASET=${NODEHEAD_DATASET:?set NODEHEAD_DATASET to the HydraGNN ADIOS dataset (.bp), e.g. OMat24-v2.bp}
OUT=${NODEHEAD_OUT:-$PROJ/runs/hydragnn-nodehead/omat24-${ELEMENTS// /}}
STRATEGIES=${NODEHEAD_STRATEGIES:-frozen}
declare -A EPOCHS=([frozen]=${NODEHEAD_EPOCHS_frozen:-25} [unfrozen]=${NODEHEAD_EPOCHS_unfrozen:-12})
declare -A LR=([frozen]=${NODEHEAD_LR_frozen:-1e-3} [unfrozen]=${NODEHEAD_LR_unfrozen:-3e-4})
BATCH=${NODEHEAD_BATCH:-8}
LAYERS=${NODEHEAD_LAYERS:-128 128}
MAX_NEIGHBOURS=${NODEHEAD_MAX_NEIGHBOURS:-80}
SEED=${NODEHEAD_SEED:-0}
WARM_EPOCHS=${NODEHEAD_WARMSTART_EPOCHS:-0}
WARM_LR=${NODEHEAD_WARMSTART_LR:-1e-5}
TAG=${NODEHEAD_TAG:-}
HEAD_ACT=${NODEHEAD_HEAD_ACTIVATION:-pretrained}
BACKBONE_ACT=${NODEHEAD_BACKBONE_ACTIVATION:-pretrained}
export HYDRAGNN_FT_REPO="${HYDRAGNN_FT_REPO:-$PROJ/HydraGNN_GFM_FineTuning4Materials}"
mkdir -p "$OUT"

source /sw/frontier/miniforge3/23.11.0-0/etc/profile.d/conda.sh
source "$REPO/deployments/frontier/setup/frontier-module-stack.sh"
load_frontier_rocm72_modules
source activate "$VENV"

hydragnn_export_pythonpath
export PYTHONPATH="$REPO/src:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_USER_DB_PATH=/tmp/miopen-$SLURM_JOB_ID
mkdir -p "$MIOPEN_USER_DB_PATH"
export PYTORCH_ROCM_ARCH=gfx90a
export ROCM_ARCH=gfx90a
export LD_LIBRARY_PATH="$VENV/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export XALT_EXECUTABLE_TRACKING=no

echo "=========================================="
echo "[Frontier HydraGNN node-sum head]  $(date)  job ${SLURM_JOB_ID:-N/A} on $(hostname)"
echo "Elements: $ELEMENTS  strategies: $STRATEGIES  layers: $LAYERS"
echo "Activations: head $HEAD_ACT  backbone $BACKBONE_ACT  tag '${TAG}'"
for st in $STRATEGIES; do echo "  $st: epochs ${EPOCHS[$st]}  lr ${LR[$st]}"; done
echo "Dataset:  $DATASET"
echo "Output:   $OUT"
echo "=========================================="

cd "$REPO"
# Jobs with different NODEHEAD_TAG values share $OUT/subset: the extractor takes a lock, then
# reuses a finished subset of the same dataset and elements or extracts it once.
# shellcheck disable=SC2086
python -m matsim_agents.backends.mlip.training.hydragnn_adios_subset \
  --dataset "$DATASET" --output-dir "$OUT/subset" --elements $ELEMENTS

# train STRATEGY NAME INIT_LOGDIR EPOCHS LR: fine-tune into $OUT/model-NAME, then gate it.
train() {
  local st=$1 name=$2 init=$3 epochs=$4 lr=$5 model=$OUT/model-$2$TAG
  # shellcheck disable=SC2086
  srun -N 1 -n 1 -c 7 --gpus-per-task=1 --gpu-bind=closest --exact \
    python -m matsim_agents.backends.mlip.training.finetune_hydragnn_newhead \
      --dataset "$OUT/subset/trainset.extxyz" --validation-dataset "$OUT/subset/valset.extxyz" \
      --energy-labels pretraining --readout node_sum --node-head-layers $LAYERS \
      --strategy "$st" --max-neighbours "$MAX_NEIGHBOURS" \
      --head-activation "$HEAD_ACT" --backbone-activation "$BACKBONE_ACT" \
      --gfm-logdir "$init" --output-dir "$model" \
      --epochs "$epochs" --lr "$lr" --batch-size "$BATCH" --seed "$SEED" \
      > "$OUT/train-$name$TAG.log" 2>&1 || return 1  # errexit is off under `if train`
  srun -N 1 -n 1 -c 7 --gpus-per-task=1 --gpu-bind=closest --exact \
    python scripts/diagnostics/hydragnn_extensivity_gate.py --logdir "$model" \
      --element "$GATE_ELEMENT" --lattice "$GATE_LATTICE" --a "$GATE_A" \
      --test-split "$OUT/subset/testset.extxyz" --out "$model/extensivity-gate.json" \
      --baseline-logdir "$HYDRAGNN_BEST6_LOGDIR" --baseline-spin 1 \
      --baseline-max-neighbours "$MAX_NEIGHBOURS" > "$OUT/gate-$name$TAG.log" 2>&1
}

declare -A PIDS=()
for st in $STRATEGIES; do
  [[ -n "${EPOCHS[$st]:-}" ]] || { echo "unknown strategy $st"; exit 2; }
  train "$st" "$st" "$HYDRAGNN_BEST6_LOGDIR" "${EPOCHS[$st]}" "${LR[$st]}" &
  PIDS[$st]=$!
done
status=0
for st in "${!PIDS[@]}"; do
  if wait "${PIDS[$st]}"; then echo "[$(date)] $st: done"; else echo "[$(date)] $st: FAILED"; status=1; fi
  tail -n 8 "$OUT/gate-$st$TAG.log" 2>/dev/null || tail -n 20 "$OUT/train-$st$TAG.log"
done
if (( WARM_EPOCHS > 0 )); then
  [[ -f "$OUT/model-frozen$TAG/newhead.json" ]] || { echo "warm start needs model-frozen$TAG"; exit 1; }
  if train unfrozen warmstart "$OUT/model-frozen$TAG" "$WARM_EPOCHS" "$WARM_LR"; then
    echo "[$(date)] warmstart: done"
  else
    echo "[$(date)] warmstart: FAILED"; status=1
  fi
  tail -n 8 "$OUT/gate-warmstart$TAG.log" 2>/dev/null || tail -n 20 "$OUT/train-warmstart$TAG.log"
fi
echo "[$(date)] Node-sum heads finished in $OUT"
exit $status
