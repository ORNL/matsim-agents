#!/bin/bash
# ---------------------------------------------------------------------------
# Download models to local storage on Lux, including the gated ones.
# For the open-access set only, use download-open-models-lux.sh.
#
# Lux compute nodes have no outbound network, so this runs on a login node, not via sbatch:
#   nohup bash deployments/lux/download/download-models-lux.sh > dl-models.log 2>&1 &
#
# A subset:
#   MODEL_IDS="Qwen/Qwen2.5-14B-Instruct meta-llama/Llama-3.1-8B-Instruct" \
#   bash deployments/lux/download/download-models-lux.sh
#
# Alternate destination:
#   MODEL_ROOT=/path/to/project/models bash deployments/lux/download/download-models-lux.sh
#
# Notes:
# - Llama and Muse Spark Open require gated access. Run "$REPO/.venv/bin/hf auth login" first.
# - DeepSeek-V4-Pro (~865 GB) is included only when HF_TOKEN or HUGGING_FACE_HUB_TOKEN is set.
# - Downloads are resumable; rerunning skips completed files.
# ---------------------------------------------------------------------------

set -euo pipefail

# This script never installs or upgrades Python packages; if `hf` is missing,
# rebuild the environment with deployments/lux/setup/install.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
[[ ! -f "${REPO}/pyproject.toml" ]] && REPO=${PROJECT_ROOT:?export PROJECT_ROOT}
PROJ="$(dirname "${REPO}")"
VENV=$REPO/.venv
MODEL_ROOT=${MODEL_ROOT:-$PROJ/models}
RUN_DIR=$PROJ/runs/download-models-$(date +%Y%m%dT%H%M%S)
mkdir -p "$RUN_DIR" "$MODEL_ROOT"

HF="$VENV/bin/hf"
if [[ ! -x "$HF" ]]; then
  echo "ERROR: hf CLI not found in $VENV." >&2
  echo "Rebuild the Lux environment with: bash deployments/lux/setup/install.sh" >&2
  exit 1
fi

DEFAULT_MODELS=(
  # --- Qwen2.5 ---
  "Qwen/Qwen2.5-72B-Instruct"
  "Qwen/Qwen2.5-14B-Instruct"
  # --- Qwen3 (MoE / dense) ---
  "Qwen/Qwen3.6-27B"
  "Qwen/Qwen3.6-35B-A3B"
  "Qwen/Qwen3-235B-A22B-Instruct-2507"
  "Qwen/Qwen3-235B-A22B-Thinking-2507"
  # --- Kimi / GLM ---
  "moonshotai/Kimi-K2.5"
  "zai-org/GLM-4.7"
  "zai-org/GLM-4.7-Flash"
  # --- Meta Llama (gated: requires hf auth login) ---
  "meta-llama/Llama-3.3-70B-Instruct"
  "meta-llama/Llama-3.1-70B-Instruct"
  "meta-llama/Llama-3.1-8B-Instruct"
  # --- Mistral ---
  "mistralai/Mixtral-8x22B-Instruct-v0.1"
  "mistralai/Mistral-Large-3-675B-Instruct-2512"
  "mistralai/Devstral-2-123B-Instruct-2512"
  # --- DeepSeek ---
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
  "deepseek-ai/DeepSeek-V3.2"
  # --- Google Gemma ---
  "google/gemma-4-31B-it"
  "google/gemma-4-26B-A4B-it"
  # --- SmolLM ---
  "HuggingFaceTB/SmolLM3-3B"
  # --- Fall 2026 open-weight releases ---
  "meta-models/Muse-Spark-Open-816B-A42B"
  "mistralai/Mistral-Large-4-1T-A52B"
  "deepseek-ai/DeepSeek-V4.1-Flash-1017"
  "moonshotai/Kimi-K3.1-Pro"
  "zai-org/GLM-5.3"
  "zai-org/GLM-5.3-Flash"
  "Qwen/Qwen3.8-27B"
)

# Gated models that require HUGGING_FACE_HUB_TOKEN (not just hf auth login)
GATED_MODELS=(
  "deepseek-ai/DeepSeek-V4-Pro"
)

if [[ -n "${MODEL_IDS:-}" ]]; then
  # shellcheck disable=SC2206
  MODELS=( ${MODEL_IDS} )
else
  MODELS=("${DEFAULT_MODELS[@]}")
  if [[ -n "${HUGGING_FACE_HUB_TOKEN:-}${HF_TOKEN:-}" ]]; then
    MODELS+=("${GATED_MODELS[@]}")
    echo "[$(date)] Hugging Face token set — including gated models: ${GATED_MODELS[*]}"
  else
    echo "[$(date)] HF_TOKEN / HUGGING_FACE_HUB_TOKEN not set — skipping: ${GATED_MODELS[*]}"
  fi
fi

echo "[$(date)] Download destination: $MODEL_ROOT"
echo "[$(date)] Models to download:"
for m in "${MODELS[@]}"; do echo "  - $m"; done

failed=0
for model_id in "${MODELS[@]}"; do
  leaf="${model_id##*/}"
  dest="$MODEL_ROOT/$leaf"
  log="$RUN_DIR/${leaf}.download.log"

  mkdir -p "$dest"
  echo
  echo "[$(date)] Downloading $model_id -> $dest"
  if "$HF" download "$model_id" --local-dir "$dest" >"$log" 2>&1; then
    shards=$(ls "$dest"/*.safetensors 2>/dev/null | wc -l || true)
    echo "[$(date)] DONE: $model_id (safetensors shards: $shards)"
  else
    echo "[$(date)] FAILED: $model_id (see $log)"
    failed=$((failed + 1))
  fi
done

echo
echo "[$(date)] Completed download job ($failed failed). Logs in $RUN_DIR"
[[ "$failed" -eq 0 ]]
