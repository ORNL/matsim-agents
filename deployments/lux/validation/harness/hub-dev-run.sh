#!/usr/bin/env bash
# Runs pw.x test-suite inputs with a development GPU build (default: build-gpu/bin) into
# runs/<label>/<dir>/<input>/, one Slurm step each, untraced, for comparison with runs/cpu.
# usage (login node): SLURM_JOB_ID=<allocation> hub-dev-run.sh <label> <list-file>   (list lines: <dir> <input>)
set -uo pipefail
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
ROOT=${QE_LUX}
FT="${ROOT}/feature-tests"
label="$1"
list="$2"
BIN="${DEV_BIN:-${ROOT}/build-gpu/bin}"
module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 OMP_TARGET_OFFLOAD=MANDATORY ESPRESSO_PSEUDO="${FT}/pseudo"
# DEV_RANKS>1: that many ranks, one GPU each; DEV_PAR_ARGS (e.g. "-nk 2") goes to pw.x.
step=(srun --jobid="${SLURM_JOB_ID}" --overlap --ntasks="${DEV_RANKS:-1}")
if [[ "${DEV_CPU:-0}" != 1 ]]; then
    if [[ "${DEV_RANKS:-1}" -gt 1 ]]; then step+=(--gpus-per-task=1); else step+=(--gpus=1); fi
fi
read -r -a par <<< "${DEV_PAR_ARGS:-}"
mkdir -p "${FT}/runs/${label}"
while read -r dir input; do
    [[ -n "${dir}" && "${dir}" != \#* ]] || continue
    run="${FT}/runs/${label}/${dir}/${input%.in}"
    rm -rf "${run}"
    mkdir -p "${run}"
    cd "${run}" || exit 1
    cp "${ROOT}/src/test-suite/${dir}/${input}" .
    export ESPRESSO_TMPDIR="${run}/tmp"
    start=$(date +%s.%N)
    timeout 900 "${step[@]}" "${BIN}/pw.x" "${par[@]}" -in "${input}" < /dev/null > out 2> err
    status=$?
    rm -rf "${run}/tmp"
    printf '%s %s %s %.1f\n' "${dir}" "${input}" "${status}" "$(echo "$(date +%s.%N) - ${start}" | bc)" \
        | tee -a "${FT}/runs/${label}/status.txt"
done < "${list}"
