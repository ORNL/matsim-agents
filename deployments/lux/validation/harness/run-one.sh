#!/usr/bin/env bash
# Runs one QE test-suite input with the GPU build or the CPU reference build (one Slurm step per test).
# usage: run-one.sh <gpu|cpu> <test-suite-dir> <input>
set -uo pipefail
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
ROOT=${QE_LUX}
FT="${ROOT}/feature-tests"
mode="$1"
dir="$2"
input="$3"
module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 ESPRESSO_PSEUDO="${FT}/pseudo"
case "${mode}" in
    gpu) PW="${GPU_PW:-${ROOT}/release/develop_omp5-gpu-47ac73d3/bin/pw.x}"; export OMP_TARGET_OFFLOAD=MANDATORY ;;
    cpu) PW="${ROOT}/release/develop_omp5-cpu-47ac73d3/bin/pw.x" ;;
    *) echo "usage: $0 <gpu|cpu> <test-suite-dir> <input>" >&2; exit 2 ;;
esac
run="${FT}/runs/${mode}${RUN_SUFFIX:-}/${dir}/${input%.in}"
rm -rf "${run}"
mkdir -p "${run}"
cd "${run}" || exit 1
cp "${ROOT}/src/test-suite/${dir}/${input}" .
# TEST_CHAIN=1 keeps one scratch directory per suite so nscf tests can read the preceding scf.
if [[ "${TEST_CHAIN:-0}" == 1 ]]; then
    export ESPRESSO_TMPDIR="${FT}/runs/${mode}${RUN_SUFFIX:-}/${dir}/tmp-chain"
else
    export ESPRESSO_TMPDIR="${run}/tmp"
fi
timeout "${TEST_TIMEOUT:-600}" "${PW}" -in "${input}" > out 2> err
status=$?
[[ "${TEST_CHAIN:-0}" == 1 ]] || rm -rf "${run}/tmp"
# rocprofv3 hangs when the program aborts, so only passing GPU runs are repeated under the profiler.
if [[ "${mode}" == gpu && "${status}" -eq 0 ]]; then
    timeout "${TEST_TIMEOUT:-600}" rocprofv3 --kernel-trace --output-directory prof --output-file trace -f csv \
        -- "${PW}" -in "${input}" > out.traced 2> err.traced
    [[ "${TEST_CHAIN:-0}" == 1 ]] || rm -rf "${run}/tmp"
fi
exit "${status}"
