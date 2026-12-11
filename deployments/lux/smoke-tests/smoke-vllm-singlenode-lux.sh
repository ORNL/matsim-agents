#!/bin/bash
#SBATCH -J smoke-vllm-lux
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:45:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# ---------------------------------------------------------------------------
# Single-node smoke test: serve one local model with vLLM on Lux (MI355X) and
# answer one chat request. Lux counterpart of
# deployments/frontier/smoke-tests/smoke-vllm-singlenode-frontier.sh.
#
# Requires .venv-vllm (setup/install-vllm-rocm72-lux.sh) and the tvm-ffi
# artifact (setup/prebuild-tvm-ffi-lux.sh).
#
#   PROJECT_ROOT=$PWD sbatch -A <allocation> deployments/lux/smoke-tests/smoke-vllm-singlenode-lux.sh
#
# Override the model (the default is the 3B SmolLM3 on one GPU):
#   SMOKE_MODEL_PATH=... SMOKE_MODEL_NAME=... SMOKE_TP=8 sbatch -A <allocation> ...
# ---------------------------------------------------------------------------

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." 2>/dev/null && pwd)"
[[ ! -f "${REPO}/pyproject.toml" ]] && REPO=${PROJECT_ROOT:?export PROJECT_ROOT}
PROJ="$(dirname "${REPO}")"
VENV="${MATSIM_VLLM_VENV:-$REPO/.venv-vllm}"
SMOKE_MODEL_PATH=${SMOKE_MODEL_PATH:-$PROJ/models/SmolLM3-3B}
SMOKE_MODEL_NAME=${SMOKE_MODEL_NAME:-HuggingFaceTB/SmolLM3-3B}
SMOKE_TP=${SMOKE_TP:-1}
SMOKE_PORT=${SMOKE_PORT:-8000}
SMOKE_MAX_MODEL_LEN=${SMOKE_MAX_MODEL_LEN:-4096}
RUN_DIR=$PROJ/runs/smoke-vllm-lux-${SLURM_JOB_ID:-local}
mkdir -p "$RUN_DIR"
[[ -d "$SMOKE_MODEL_PATH" ]] || { echo "ERROR: model not found: $SMOKE_MODEL_PATH" >&2; exit 2; }

set +eu
source /sw/lux/init/profile
set -u
module reset
module load rocm/7.2.4 gcc/14.4.0
source "$VENV/bin/activate"
[[ -x "$VENV/bin/vllm" ]] || { echo "ERROR: vllm not found in $VENV" >&2; exit 2; }

export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 RAY_USAGE_STATS_ENABLED=0
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ftp_proxy FTP_PROXY all_proxy ALL_PROXY
export no_proxy='*' NO_PROXY='*'
export VLLM_CUDART_SO_PATH=/opt/rocm-7.2.4/lib/libamdhip64.so
export VLLM_NCCL_SO_PATH=/opt/rocm-7.2.4/lib/librccl.so.1
export LD_LIBRARY_PATH="$VENV/lib/python3.13/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export HSA_NO_SCRATCH_RECLAIM=1 PYTORCH_ROCM_ARCH=gfx950 ROCM_ARCH=gfx950
export VLLM_CACHE_ROOT=$RUN_DIR/vllm-cache TRITON_CACHE_DIR=$RUN_DIR/vllm-cache/triton
export MIOPEN_DISABLE_CACHE=1 MIOPEN_USER_DB_PATH=$RUN_DIR/miopen
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$MIOPEN_USER_DB_PATH"
source "$REPO/deployments/frontier/setup/tvm-ffi-artifact.sh"
require_tvm_ffi_artifact "$REPO" "$VENV" || exit 2
rm -f ~/.cache/tvm-ffi/*.lock 2>/dev/null || true
export VLLM_WORKER_MULTIPROC_METHOD=spawn RAY_ADDRESS=""
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

echo "Node: $(hostname)  model: $SMOKE_MODEL_NAME  TP: $SMOKE_TP  run: $RUN_DIR"
python -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__, 'gpus', torch.cuda.device_count())"

VLLM_LOG=$RUN_DIR/vllm-server.log
"$VENV/bin/vllm" serve "$SMOKE_MODEL_PATH" \
  --served-model-name "$SMOKE_MODEL_NAME" \
  --tensor-parallel-size "$SMOKE_TP" \
  --dtype bfloat16 --max-model-len "$SMOKE_MAX_MODEL_LEN" \
  --enforce-eager --trust-remote-code \
  --host 127.0.0.1 --port "$SMOKE_PORT" > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 180); do
  curl -fsS "http://127.0.0.1:${SMOKE_PORT}/health" >/dev/null 2>&1 && break
  kill -0 "$VLLM_PID" 2>/dev/null || { echo "FAIL: vLLM exited"; tail -40 "$VLLM_LOG"; exit 1; }
  sleep 5
done
curl -fsS "http://127.0.0.1:${SMOKE_PORT}/health" >/dev/null || { echo "FAIL: not healthy"; tail -40 "$VLLM_LOG"; exit 1; }

REPLY=$(curl -fsS "http://127.0.0.1:${SMOKE_PORT}/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"${SMOKE_MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Reply with the number only.\"}],\"max_tokens\":1024,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}")
echo "$REPLY" > "$RUN_DIR/reply.json"
python - "$RUN_DIR/reply.json" <<'PY'
import json, re, sys
reply = json.load(open(sys.argv[1]))
text = reply["choices"][0]["message"]["content"] or ""
print("reply:", text.strip()[-200:])
# Models often answer in a sentence; the final number must be exactly 391 (1391, -391, 0.391 fail).
numbers = re.findall(r"[-+]?\d+(?:[.,]\d+)*", text)
sys.exit(0 if numbers and numbers[-1].lstrip("+") == "391" else 1)
PY
status=$?
[[ $status -eq 0 ]] && echo "PASS: vLLM served $SMOKE_MODEL_NAME on Lux" || echo "FAIL: wrong or empty answer"
exit $status
