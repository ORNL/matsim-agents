#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --time=00:25:00
#SBATCH --job-name=qe-silicon-check
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/silicon-%j.out

# Silicon reference checks of the installed GPU pw.x against the CPU build of the same source.
set -uo pipefail
ROOT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux
FT="${ROOT}/feature-tests"
GPU="${GPU_PW:-${ROOT}/release/develop_omp5-gpu-47ac73d3/bin/pw.x}"
CPU="${ROOT}/release/develop_omp5-cpu-47ac73d3/bin/pw.x"
module reset
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 OMP_TARGET_OFFLOAD=MANDATORY

check() { # <label> <input> <binary> <ranks> [srun gpu options...]
    local label="$1" input="$2" binary="$3" ranks="$4"
    shift 4
    local run="${FT}/runs/silicon${RUN_SUFFIX:-}/${label}"
    rm -rf "${run}"
    mkdir -p "${run}"
    cp "${ROOT}/smoke-test/${input}" "${run}/scf.in"
    cp "${ROOT}/smoke-test/Si.pz-vbc.UPF" "${run}/"
    (cd "${run}" && srun --ntasks="${ranks}" "$@" "${binary}" -in scf.in < /dev/null > out 2> err)
    printf '%-22s exit=%s %s\n' "${label}" "$?" \
        "$(grep -E '^!|atom    [12] type  1   force|P=|PWSCF .*WALL' "${run}/out" | tail -n 5 | tr -s ' ' | tr '\n' ';')"
    rm -rf "${run}/pwscf.save"
}

check si2-tight-gpu1 scf-tight.in "${GPU}" 1 --gpus-per-task=1
check si2-tight-gpu2 scf-tight.in "${GPU}" 2 --gpus-per-task=1
check si2-tight-cpu1 scf-tight.in "${CPU}" 1
check si2-tight-cpu2 scf-tight.in "${CPU}" 2
check si64-gpu1 si64-scf.in "${GPU}" 1 --gpus-per-task=1
check si64-cpu8 si64-scf.in "${CPU}" 8
check si64-gpu2-nopool si64-scf.in "${GPU}" 2 --gpus-per-task=1
