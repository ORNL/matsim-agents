#!/bin/bash
#SBATCH -J mag-train
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -o mag-train-%j.out
#SBATCH -e mag-train-%j.err
# Usage: MAG_ELEMENTS="Cr" sbatch -A <acct> train_compare.sbatch <repo> <data_dir> <reference_manifest> <out_dir>
# Fine-tunes branch-7 heads with and without magnetic node inputs, frozen and unfrozen,
# one GCD each, on the same train/validation split. MAG_ELEMENTS (space separated) declares
# the magnetizable elements the magnetic heads record.
set -euo pipefail
REPO="$1"; DATA="$2"; REFS="$3"; OUT="$4"
: "${MAG_ELEMENTS:?set MAG_ELEMENTS to the magnetizable element symbols, e.g. \"Cr\"}"
source "$REPO/deployments/common/hydragnn-env.sh"
source /sw/frontier/miniforge3/23.11.0-0/etc/profile.d/conda.sh
source "$REPO/deployments/frontier/setup/frontier-module-stack.sh"
load_frontier_rocm72_modules
source activate "$REPO/.venv"
hydragnn_export_pythonpath
export PYTHONPATH="$REPO/src:$PYTHONPATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MIOPEN_DISABLE_CACHE=1 MIOPEN_USER_DB_PATH=/tmp/miopen-$SLURM_JOB_ID
mkdir -p "$MIOPEN_USER_DB_PATH" "$OUT"
export LD_LIBRARY_PATH="$REPO/.venv/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export XALT_EXECUTABLE_TRACKING=no
cd "$REPO"
declare -A LR=([frozen]=1e-3 [unfrozen]=3e-4)
train() {
  local st=$1 kind=$2; shift 2
  srun -N 1 -n 1 -c 7 --gpus-per-task=1 --gpu-bind=closest --exact \
    python -m matsim_agents.backends.mlip.training.finetune_hydragnn_newhead \
      --dataset "$DATA/train.extxyz" --validation-dataset "$DATA/validation.extxyz" \
      --elemental-reference-manifest "$REFS" --strategy "$st" \
      --gfm-logdir "$HYDRAGNN_BEST6_LOGDIR" --output-dir "$OUT/model-$kind-$st" \
      --epochs "${MAG_EPOCHS:-150}" --lr "${LR[$st]}" --batch-size 4 --seed 0 "$@" \
      > "$OUT/train-$kind-$st.log" 2>&1
}
pids=()
for st in frozen unfrozen; do
  train "$st" plain & pids+=($!)
  # shellcheck disable=SC2086
  train "$st" magnetic --magnetic-cutoff "${MAG_CUTOFF:-5.0}" --magnetic-elements $MAG_ELEMENTS & pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
for f in "$OUT"/train-*.log; do echo "== $f"; tail -n 5 "$f"; done
exit $status
