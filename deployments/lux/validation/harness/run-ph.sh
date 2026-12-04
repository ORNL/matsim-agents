#!/usr/bin/env bash
# Runs the pw.x -> ph.x chains of QE's phonon test suites with the GPU build or the CPU reference build.
# usage (login node): SLURM_JOB_ID=<allocation> run-ph.sh <gpu|cpu> <list-file>   (list lines: <suite> <pw|ph> <input>)
set -uo pipefail
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
ROOT=${QE_LUX}
FT="${ROOT}/feature-tests"
mode="$1"
list="$2"
module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1
case "${mode}" in
    gpu) BIN="${QE_BIN_DIR:-${ROOT}/build-gpu/bin}"; export OMP_TARGET_OFFLOAD=MANDATORY
         step=(srun --jobid="${SLURM_JOB_ID}" --overlap --ntasks=1 --gpus=1) ;;
    cpu) BIN="${ROOT}/release/develop_omp5-cpu-47ac73d3/bin"
         step=(srun --jobid="${SLURM_JOB_ID}" --overlap --ntasks="${CPU_RANKS:-4}") ;;
    *) echo "usage: $0 <gpu|cpu> <list-file>" >&2; exit 2 ;;
esac
# The inputs hardcode pseudo_dir='../../pseudo/' and, in places, outdir='../../tempdir/'.
base="${FT}/runs/ph-${mode}${RUN_SUFFIX:-}"
mkdir -p "${base}/suites" "${base}/tempdir"
ln -sfn "${FT}/pseudo" "${base}/pseudo"
export ESPRESSO_PSEUDO="${FT}/pseudo"
previous=""
while read -r suite program input; do
    [[ -n "${suite}" ]] || continue
    run="${base}/suites/${suite}"
    if [[ "${suite}" != "${previous}" ]]; then
        rm -rf "${run}"
        mkdir -p "${run}"
        cp "${ROOT}/src/test-suite/${suite}"/*.in "${run}/"
        previous="${suite}"
    fi
    cd "${run}" || exit 1
    export ESPRESSO_TMPDIR="${run}/tmp"
    start=$(date +%s.%N)
    # One Slurm step per program run: an aborting run cancels only its own step.
    if [[ "${mode}" == gpu && "${program}" == ph && "${PH_TRACE:-1}" == 1 ]]; then
        "${step[@]}" rocprofv3 --kernel-trace --output-directory "prof-${input}" --output-file trace -f csv \
            -- "${BIN}/${program}.x" -in "${input}" < /dev/null > "${input}.out" 2> "${input}.err"
    else
        "${step[@]}" "${BIN}/${program}.x" -in "${input}" < /dev/null > "${input}.out" 2> "${input}.err"
    fi
    status=$?
    printf '%s %s %s %s %.1f\n' "${suite}" "${program}" "${input}" "${status}" "$(echo "$(date +%s.%N) - ${start}" | bc)" \
        | tee -a "${base}/status.txt"
done < "${list}"
