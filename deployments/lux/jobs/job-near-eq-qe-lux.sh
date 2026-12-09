#!/bin/bash
#SBATCH -J near-eq-qe
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# =============================================================================
# Label a near-equilibrium dataset (scripts/datasets/near_equilibrium_qe.py) with QE on one Lux
# node. Small cells (<= CPU_MAX_ATOMS) run on the CPU build, CPU_SLOTS at a time with
# CPU_RANKS ranks each. Larger cells run on the GPU build, one GPU per frame, at the same
# time as the CPU frames. Resumable: frames with a complete result.json of the same structure
# and QE settings are skipped.
#
#   sbatch -A <account> deployments/lux/jobs/job-near-eq-qe-lux.sh <data_root> <element>...
#
# <data_root>/<element>/structures.extxyz comes from `near_equilibrium_qe.py build`.
# Environment: PSEUDO_DIR (required), ECUTWFC_RY=180 ECUTRHO_RY=2160 DEGAUSS_RY=0.01,
# CONV_THR_RY=1e-9, CPU_SLOTS=8 CPU_RANKS=12 CPU_MAX_ATOMS=16, GPU_SLOTS=8 GPU_THREADS=4,
# GPUS_PER_FRAME=1 (one rank and one k-point pool per GPU), POOLS=both|cpu|gpu,
# LIMIT (frames per element and pool, for a smoke test), EXTRA_ELEMENTS (e.g. "Re Os H He":
# pseudopotentials added to the six alloy elements; off by default, because every listed UPF
# enters the settings fingerprint and would invalidate existing labels), SHARD (i/n: this job
# labels frames i, i+n, ... of each pool, so n jobs can share one data root; collect is skipped),
# QE_CHECKPOINT=true QE_CHECKPOINT_MARGIN_SEC=900 (stop pw.x before the job end and resume the
# frame in the next job on the same data root; does not enter the settings fingerprint).
# =============================================================================
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: $0 <data_root> <element>..." >&2; exit 2; }
DATA_ROOT="$(cd "$1" && pwd)"; shift
REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[[ -f "${REPO}/pyproject.toml" ]] || { echo "run from the matsim-agents root" >&2; exit 2; }
cd "${REPO}"
: "${PSEUDO_DIR:?set PSEUDO_DIR to the pslibrary 1.0.0 PBE PAW directory}"
QE_LUX="${REPO}/external/quantum-espresso/lux/release"
CPU_PW="${CPU_PW:-${QE_LUX}/develop_omp5-cpu-47ac73d3/bin/pw.x}"
GPU_PW="${GPU_PW:-${QE_LUX}/develop_omp5-gpu-2a3c7844/bin/pw.x}"
CPU_SLOTS="${CPU_SLOTS:-8}"; CPU_RANKS="${CPU_RANKS:-12}"; CPU_MAX_ATOMS="${CPU_MAX_ATOMS:-16}"
GPU_THREADS="${GPU_THREADS:-4}"; GPUS_PER_FRAME="${GPUS_PER_FRAME:-1}"
GPU_SLOTS="${GPU_SLOTS:-$(( 8 / GPUS_PER_FRAME ))}"; POOLS="${POOLS:-both}"
LIMIT_ARGS=(); [[ -n "${LIMIT:-}" ]] && LIMIT_ARGS=(--limit "${LIMIT}")
[[ -n "${SHARD:-}" ]] && LIMIT_ARGS+=(--shard "${SHARD}")

qe_config() {  # <pw_bin> <wrapper> <out>
  cat > "$3" <<EOF
pw_bin: $1
pw_wrapper: $2
pseudo_dir: ${PSEUDO_DIR}
pseudopotentials:
$(for el in W Ta Mo Cr Hf; do echo "  ${el}: ${el}.pbe-spn-kjpaw_psl.1.0.0.UPF"; done)
  V: V.pbe-spnl-kjpaw_psl.1.0.0.UPF
$(for el in ${EXTRA_ELEMENTS:-}; do
  case "${el}" in
    H|He) echo "  ${el}: ${el}.pbe-kjpaw_psl.1.0.0.UPF" ;;
    *) echo "  ${el}: ${el}.pbe-spn-kjpaw_psl.1.0.0.UPF" ;;
  esac
done)
ecutwfc_ry: ${ECUTWFC_RY:-180.0}
ecutrho_ry: ${ECUTRHO_RY:-2160.0}
occupations: smearing
smearing: mv
degauss_ry: ${DEGAUSS_RY:-0.01}
functional: PBE
extra_electrons: {conv_thr: ${CONV_THR_RY:-1.0e-9}, mixing_beta: 0.3, electron_maxstep: 200}
timeout_sec: 21600
checkpoint: {enabled: ${QE_CHECKPOINT:-true}, margin_sec: ${QE_CHECKPOINT_MARGIN_SEC:-900}}
EOF
}
# pw.x stops cleanly at min(timeout_sec, job end) - margin and the next job resumes the frame
# (backends/dft/qe_checkpoint.py). The job end comes from SLURM_JOB_END_TIME; derive it if unset.
if [[ -n "${SLURM_JOB_ID:-}" && -z "${SLURM_JOB_END_TIME:-}" ]]; then
  SLURM_JOB_END_TIME="$(date -d "$(squeue -h -j "${SLURM_JOB_ID}" -o %e)" +%s)" \
    && export SLURM_JOB_END_TIME || unset SLURM_JOB_END_TIME
fi
qe_config "${CPU_PW}" "${REPO}/deployments/lux/launchers/_qe-step-cpu-lux.sh" "${DATA_ROOT}/qe-cpu.yaml"
qe_config "${GPU_PW}" "${REPO}/deployments/lux/launchers/_qe-step-lux.sh" "${DATA_ROOT}/qe-gpu.yaml"

source /sw/lux/init/profile
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
PY="${MATSIM_PY:-${REPO}/.venv/bin/python}"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
SCRIPT="${REPO}/scripts/datasets/near_equilibrium_qe.py"

rc=0
run_cpu() {  # keep labelling the other elements after a failure, but report it
  local st=0
  for el in "$@"; do
    "${PY}" "${SCRIPT}" label --structures "${DATA_ROOT}/${el}/structures.extxyz" \
      --qe-config "${DATA_ROOT}/qe-cpu.yaml" --workdir "${DATA_ROOT}/${el}/runs" \
      --max-atoms "${CPU_MAX_ATOMS}" --slots "${CPU_SLOTS}" --ranks "${CPU_RANKS}" \
      "${LIMIT_ARGS[@]}" || st=1
  done
  return "${st}"
}
cpu_pid=""
if [[ "${POOLS}" != gpu ]]; then
  run_cpu "$@" > "${DATA_ROOT}/label-cpu-${SLURM_JOB_ID:-local}.log" 2>&1 &
  cpu_pid=$!
fi
if [[ "${POOLS}" != cpu ]]; then
  for el in "$@"; do
    QE_NPOOL="${QE_NPOOL:-${GPUS_PER_FRAME}}" "${PY}" "${SCRIPT}" label \
      --structures "${DATA_ROOT}/${el}/structures.extxyz" \
      --qe-config "${DATA_ROOT}/qe-gpu.yaml" --workdir "${DATA_ROOT}/${el}/runs" \
      --min-atoms $(( CPU_MAX_ATOMS + 1 )) --slots "${GPU_SLOTS}" --ranks "${GPUS_PER_FRAME}" \
      --gpus-per-slot "${GPUS_PER_FRAME}" --threads "${GPU_THREADS}" --gpu "${LIMIT_ARGS[@]}" || rc=1
  done
fi
if [[ -n "${cpu_pid}" ]]; then wait "${cpu_pid}" || rc=1; fi
[[ -n "${SHARD:-}" ]] && exit "${rc}"  # the other shards' frames are not done yet: collect once
for el in "$@"; do
  "${PY}" "${SCRIPT}" collect --structures "${DATA_ROOT}/${el}/structures.extxyz" \
    --workdir "${DATA_ROOT}/${el}/runs" --out "${DATA_ROOT}/${el}/labelled.extxyz" || rc=1
done
exit "${rc}"
