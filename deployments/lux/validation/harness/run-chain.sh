#!/usr/bin/env bash
# Runs multi-program QE test chains with the GPU install (falling back to the CPU install for
# programs that have no GPU build) or with the CPU install only. One Slurm step per program run.
# usage (login node or batch script): SLURM_JOB_ID=<allocation> run-chain.sh <tag> <gpu|cpu> <list-file>
#   list lines: <suite> <code> <program> <input>; suites come from src/test-suite or ${SUITE_SRC}
set -uo pipefail
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
ROOT=${QE_LUX}
FT="${ROOT}/feature-tests"
tag="$1"
mode="$2"
list="$3"
module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 OMP_TARGET_OFFLOAD=MANDATORY
GPU_BIN="${GPU_BIN:-${ROOT}/release/develop_omp5-gpu-47ac73d3/bin}"
CPU_BIN="${CPU_BIN:-${ROOT}/release/develop_omp5-cpu-47ac73d3/bin}"
suite_src="${SUITE_SRC:-${ROOT}/src/test-suite}"
# The inputs hardcode pseudo_dir='../../pseudo/' and, in places, outdir='../../tempdir/'.
base="${FT}/runs/${tag}-${mode}${RUN_SUFFIX:-}"
mkdir -p "${base}/suites" "${base}/tempdir"
ln -sfn "${FT}/pseudo" "${base}/pseudo"
export ESPRESSO_PSEUDO="${FT}/pseudo"
previous=""
index=0
while read -r suite code program input; do
    [[ -n "${suite}" && "${suite}" != \#* ]] || continue
    run="${base}/suites/${suite}"
    if [[ "${suite}" != "${previous}" ]]; then
        rm -rf "${run}"
        mkdir -p "${run}"
        find "${suite_src}/${suite}" -mindepth 1 -maxdepth 1 ! -name 'benchmark*' -exec cp -r {} "${run}/" \;
        previous="${suite}"
        index=0
    fi
    index=$((index + 1))
    cd "${run}" || exit 1
    export ESPRESSO_TMPDIR="${run}/tmp"
    out="$(printf '%02d' "${index}")_${input}"
    where=cpu
    step=(srun --jobid="${SLURM_JOB_ID}" --overlap)
    if [[ "${mode}" == gpu && -x "${GPU_BIN}/${program}.x" ]]; then
        where=gpu
        binary="${GPU_BIN}/${program}.x"
        # GPU_RANKS>1: that many ranks, one GPU each; GPU_PAR_ARGS (e.g. "-nk 2") goes to pw/ph/hp.
        if [[ "${GPU_RANKS:-1}" -gt 1 ]]; then
            step+=(--ntasks="${GPU_RANKS}" --gpus-per-task=1)
        else
            step+=(--ntasks=1 --gpus=1)
        fi
        if [[ " ${TRACE_PROGRAMS:-} " == *" ${program} "* ]]; then
            step+=(rocprofv3 --kernel-trace --output-directory "prof-${out}" --output-file trace -f csv --)
        fi
    else
        binary="${CPU_BIN}/${program}.x"
        case "${program}" in
            pw|ph|hp) step+=(--ntasks="${CPU_RANKS:-1}") ;;
            *) step+=(--ntasks=1) ;;
        esac
    fi
    [[ "${tag}" == epw && "${code}" == 5 ]] && rm -f restart.fmt
    start=$(date +%s.%N)
    case "${program}" in
        pw|ph|hp)
            par=()
            [[ "${where}" == gpu ]] && read -r -a par <<< "${GPU_PAR_ARGS:-}"
            "${step[@]}" "${binary}" "${par[@]}" -in "${input}" < /dev/null > "${out}.out" 2> "${out}.err" ;;
        epw|neb) "${step[@]}" "${binary}" -in "${input}" < /dev/null > "${out}.out" 2> "${out}.err" ;;
        *) "${step[@]}" "${binary}" < "${input}" > "${out}.out" 2> "${out}.err" ;;
    esac
    status=$?
    # Post-steps of test-suite/run-epw.sh and run-hp.sh.
    if [[ "${tag}" == epw && ( "${program}" == ph || "${program}" == q2r ) && -f pp.in ]]; then
        python3 "${ROOT}/src/EPW/bin/pp.py" < pp.in > "${out}.gather" 2>&1
    fi
    if [[ "${program}" == hp ]]; then
        cat ./*.Hubbard_parameters.dat > "${out}.hubbard" 2> /dev/null
    fi
    # Code 8 of test-suite/run-ph.sh benchmarks the modes file instead of the output.
    if [[ "${program}" == matdyn && "${code}" == 8 ]]; then
        cp "${out}.out" "${out}.log"
        cp matdyn.modes "${out}.out"
    fi
    printf '%s %s %s %s %s %s %.1f\n' "${suite}" "${code}" "${program}" "${input}" "${where}" "${status}" \
        "$(echo "$(date +%s.%N) - ${start}" | bc)" | tee -a "${base}/status.txt"
done < "${list}"
