#!/bin/bash
#SBATCH -J ft-round
#SBATCH -t 24:00:00
#SBATCH -N 8
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# =============================================================================
# Label one round of the HydraGNN fine-tuning dataset (docs/hydragnn-finetune-dataset-protocol.md)
# with QE on N Lux nodes. One `near_equilibrium_qe.py label` process per node runs 8 frames at a
# time on that node's GPUs (1 GPU, 1 rank, 4 threads each) through srun steps pinned to the node.
#
#   sbatch -A <account> -N <n> -o <round>/jobs/%x-%j.out \
#       deployments/lux/jobs/job-finetune-round-lux.sh <round_dir>
#
# The round dir comes from scripts/datasets/finetune_round0.py build. Node k of the job labels
# shard SHARD_BASE+k of SHARD_TOTAL (frames i, i+n, ... of structures.extxyz, so every shard
# starts with the pilot and 0a frames). Jobs are chained with --dependency=afterany on the same
# SHARD_BASE: QE checkpoints stop pw.x before the job end and the next job resumes those frames;
# finished frames are skipped (same structure and settings fingerprints). Run dirs with a result
# of another structure or protocol are refused (--refuse-stale), never overwritten.
#
# Environment: PSEUDO_DIR (required), SHARD_BASE=0 SHARD_TOTAL=<nodes>, STRUCTURES (default
# <round_dir>/structures.extxyz), FRAMES_FILE (optional frame-id list), MODE=label|relax
# (relax: set 0-I, scripts/datasets/finetune_round0.py relax), GPUS_PER_FRAME=1, GPU_THREADS=4,
# QE_CHECKPOINT_MARGIN_SEC=900, QE_SEGMENT_SEC=3600, QE_MAX_SEGMENTS=48, ECUTWFC_RY=180 ECUTRHO_RY=2160 DEGAUSS_RY=0.01 CONV_THR_RY=1e-9.
# The QE settings are those of job-near-eq-qe-lux.sh (the six alloy pseudopotentials only), except
# electron_maxstep 300 (user, 2026-12-05: Cr54 AFM needed 118-150 of 200; conv_thr is unchanged).
# Segments: pw.x writes SCF restart data only when it stops cleanly (max_seconds or an EXIT file), never
# mid-SCF, so a crash loses the whole run. QE_SEGMENT_SEC caps each segment (pw.x stops and the same
# job relaunches it from the saved state at once), so a crash loses at most one segment. Segments add
# up over the frame's life, including from-scratch reruns after a crash, hence QE_MAX_SEGMENTS=48.
# The checkpoint policy is not part of the QE settings fingerprint: results stay reusable.
# =============================================================================
set -euo pipefail
[[ $# -eq 1 ]] || { echo "usage: $0 <round_dir>" >&2; exit 2; }
ROUND_DIR="$(cd "$1" && pwd)"
REPO="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[[ -f "${REPO}/pyproject.toml" ]] || { echo "run from the matsim-agents root" >&2; exit 2; }
cd "${REPO}"
: "${PSEUDO_DIR:?set PSEUDO_DIR to the pslibrary 1.0.0 PBE PAW directory}"
MODE="${MODE:-label}"
GPU_PW="${GPU_PW:-${REPO}/external/quantum-espresso/lux/release/develop_omp5-gpu-2a3c7844/bin/pw.x}"
GPUS_PER_FRAME="${GPUS_PER_FRAME:-1}"; GPU_THREADS="${GPU_THREADS:-4}"
SLOTS=$(( 8 / GPUS_PER_FRAME ))
mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname -s)}")
SHARD_BASE="${SHARD_BASE:-0}"; SHARD_TOTAL="${SHARD_TOTAL:-${#NODES[@]}}"
STRUCTURES="${STRUCTURES:-${ROUND_DIR}/structures.extxyz}"
JOB="${SLURM_JOB_ID:-local}"
mkdir -p "${ROUND_DIR}/jobs"
# Keep the exact batch script with its log (protocol section 3, rule 4).
[[ -f "$0" ]] && cp "$0" "${ROUND_DIR}/jobs/${SLURM_JOB_NAME:-ft-round}-${JOB}.sh"

if [[ -n "${SLURM_JOB_ID:-}" && -z "${SLURM_JOB_END_TIME:-}" ]]; then
  SLURM_JOB_END_TIME="$(date -d "$(squeue -h -j "${SLURM_JOB_ID}" -o %e)" +%s)" \
    && export SLURM_JOB_END_TIME || unset SLURM_JOB_END_TIME
fi
QE_YAML="${ROUND_DIR}/jobs/qe-gpu-${JOB}.yaml"
cat > "${QE_YAML}" <<EOF
pw_bin: ${GPU_PW}
pw_wrapper: ${REPO}/deployments/lux/launchers/_qe-step-lux.sh
pseudo_dir: ${PSEUDO_DIR}
pseudopotentials:
$(for el in W Ta Mo Cr Hf; do echo "  ${el}: ${el}.pbe-spn-kjpaw_psl.1.0.0.UPF"; done)
  V: V.pbe-spnl-kjpaw_psl.1.0.0.UPF
ecutwfc_ry: ${ECUTWFC_RY:-180.0}
ecutrho_ry: ${ECUTRHO_RY:-2160.0}
occupations: smearing
smearing: mv
degauss_ry: ${DEGAUSS_RY:-0.01}
functional: PBE
extra_electrons: {conv_thr: ${CONV_THR_RY:-1.0e-9}, mixing_beta: 0.3, electron_maxstep: 300}
timeout_sec: 86400
checkpoint: {enabled: true, margin_sec: ${QE_CHECKPOINT_MARGIN_SEC:-900}, segment_sec: ${QE_SEGMENT_SEC:-3600}, max_segments: ${QE_MAX_SEGMENTS:-48}}
EOF

source /sw/lux/init/profile
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
PY="${MATSIM_PY:-${REPO}/.venv/bin/python}"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
echo "[ft-round] $(date) job=${JOB} mode=${MODE} nodes=${NODES[*]} shards ${SHARD_BASE}+k of" \
  "${SHARD_TOTAL} end=${SLURM_JOB_END_TIME:-unset} repo=${REPO}" \
  "commit=$(git -C "${REPO}" rev-parse HEAD 2>/dev/null || echo unknown)"

FRAME_ARGS=(); [[ -n "${FRAMES_FILE:-}" ]] && FRAME_ARGS=(--frames-file "${FRAMES_FILE}")
pids=()
for k in "${!NODES[@]}"; do
  shard="$(( SHARD_BASE + k ))/${SHARD_TOTAL}"
  log="${ROUND_DIR}/jobs/${MODE}-${JOB}-shard$(( SHARD_BASE + k )).log"
  if [[ "${MODE}" == relax ]]; then
    QE_NPOOL="${GPUS_PER_FRAME}" "${PY}" scripts/datasets/finetune_round0.py relax \
      --round-dir "${ROUND_DIR}" --qe-config "${QE_YAML}" --host "${NODES[$k]}" --shard "${shard}" \
      --slots "${SLOTS}" --ranks "${GPUS_PER_FRAME}" --gpus-per-slot "${GPUS_PER_FRAME}" \
      --threads "${GPU_THREADS}" > "${log}" 2>&1 &
  else
    QE_NPOOL="${GPUS_PER_FRAME}" "${PY}" scripts/datasets/near_equilibrium_qe.py label \
      --structures "${STRUCTURES}" --qe-config "${QE_YAML}" --workdir "${ROUND_DIR}/runs" \
      --host "${NODES[$k]}" --shard "${shard}" --refuse-stale --gpu --min-atoms 1 \
      --slots "${SLOTS}" --ranks "${GPUS_PER_FRAME}" --gpus-per-slot "${GPUS_PER_FRAME}" \
      --threads "${GPU_THREADS}" "${FRAME_ARGS[@]}" > "${log}" 2>&1 &
  fi
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "${p}" || rc=1; done
echo "[ft-round] $(date) done rc=${rc}"
exit "${rc}"
