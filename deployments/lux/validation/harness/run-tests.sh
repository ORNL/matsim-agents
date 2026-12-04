#!/usr/bin/env bash
# Drives the feature tests from a login node, one Slurm step per test so a failing pw.x cannot cancel the sweep.
# usage: run-tests.sh <gpu|cpu> <allocation-job-id> [list-file]   (list lines: <test-suite-dir> <input>)
set -uo pipefail
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
ROOT=${QE_LUX}
FT="${ROOT}/feature-tests"
mode="$1"
job="$2"
list="${3:-${FT}/tests.txt}"
step=(srun --jobid="${job}" --overlap --ntasks=1)
[[ "${mode}" == gpu ]] && step+=(--gpus=1)
mkdir -p "${FT}/runs/${mode}${RUN_SUFFIX:-}"
while read -r dir input; do
    [[ -n "${dir}" ]] || continue
    start=$(date +%s.%N)
    "${step[@]}" bash "${FT}/run-one.sh" "${mode}" "${dir}" "${input}" < /dev/null > /dev/null 2>&1
    status=$?
    printf '%s %s %s %.1f\n' "${dir}" "${input}" "${status}" "$(echo "$(date +%s.%N) - ${start}" | bc)" \
        | tee -a "${FT}/runs/${mode}${RUN_SUFFIX:-}/status.txt"
done < "${list}"
