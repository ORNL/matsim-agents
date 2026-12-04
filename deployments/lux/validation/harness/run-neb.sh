#!/usr/bin/env bash
# Runs one NEB case with the GPU build or the CPU reference build of neb.x.
# usage: run-neb.sh <gpu|cpu> <label> <input-file> <ranks> [neb.x args...]   (inside an allocation)
set -uo pipefail
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
ROOT=${QE_LUX}
FT="${ROOT}/feature-tests"
mode="$1"
label="$2"
input="$3"
ranks="$4"
shift 4
module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 ESPRESSO_PSEUDO="${FT}/pseudo"
step=(srun --jobid="${SLURM_JOB_ID}" --overlap --ntasks="${ranks}")
case "${mode}" in
    gpu) NEB="${NEB_BIN:-${ROOT}/build-gpu/bin/neb.x}"; export OMP_TARGET_OFFLOAD=MANDATORY; step+=(--gpus-per-task=1) ;;
    cpu) NEB="${ROOT}/release/develop_omp5-cpu-47ac73d3/bin/neb.x" ;;
    *) echo "usage: $0 <gpu|cpu> <label> <input-file> <ranks> [neb.x args...]" >&2; exit 2 ;;
esac
run="${FT}/runs/neb-${mode}${RUN_SUFFIX:-}/${label}"
rm -rf "${run}"
mkdir -p "${run}"
cd "${run}" || exit 1
cp "${input}" neb.in
export ESPRESSO_TMPDIR="${run}/tmp"
if [[ "${NEB_TRACE:-0}" == 1 ]]; then
    export NEB RUN_DIR="${run}"
    "${step[@]}" bash -c 'exec rocprofv3 --kernel-trace --output-directory "${RUN_DIR}/prof/rank-${SLURM_PROCID}-$(hostname)" \
        --output-file trace -f csv -- "${NEB}" "$@"' rank "$@" -inp neb.in < /dev/null > out 2> err
else
    "${step[@]}" "${NEB}" "$@" -inp neb.in < /dev/null > out 2> err
fi
status=$?
[[ "${status}" -ne 0 && "${NEB_KEEP_TMP:-0}" == 1 ]] || rm -rf "${run}/tmp"
printf '%-8s %-22s exit=%s %s\n' "${mode}" "${label}" "${status}" \
    "$(grep -E 'activation energy|convergence achieved|path length|NEB .*WALL' out | tail -n 5 | tr -s ' ' | tr '\n' ';')"
