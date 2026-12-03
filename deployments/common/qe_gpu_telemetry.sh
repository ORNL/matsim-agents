#!/usr/bin/env bash

_qe_gpu_telemetry_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

qe_gpu_telemetry_exec() {
  local platform="$1"
  local log_path="$2"
  shift 2
  local sampler_pid=0
  local command_status=0
  local sampler_status=0

  mkdir -p "$(dirname "${log_path}")"
  python3 "${_qe_gpu_telemetry_dir}/qe_gpu_telemetry.py" sample \
    --platform "${platform}" --output "${log_path}" &
  sampler_pid=$!

  "$@" || command_status=$?
  kill -TERM "${sampler_pid}" 2>/dev/null || true
  wait "${sampler_pid}" || sampler_status=$?

  if [[ "${command_status}" -ne 0 ]]; then
    return "${command_status}"
  fi
  if [[ "${sampler_status}" -ne 0 ]]; then
    echo "QE GPU telemetry sampler failed with status ${sampler_status}" >&2
    return "${sampler_status}"
  fi
  python3 "${_qe_gpu_telemetry_dir}/qe_gpu_telemetry.py" validate \
    --platform "${platform}" --output "${log_path}"
}