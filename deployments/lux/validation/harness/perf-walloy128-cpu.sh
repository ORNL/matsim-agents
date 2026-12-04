#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --job-name=qe-perf-walloy128-cpu
#SBATCH --output=%x-%j.out
# deployments/lux/benchmarks/qe-walloy128-pw.in (three SCF iterations, -nk 8 as in the 8-GPU run of
# perf-walloy128.sh) on one full Lux node with the recipe's default CPU build (OpenMP + ScaLAPACK),
# in three ranks x threads layouts. Builds it first into ${QE_LUX}/cpu-omp-scalapack from the
# patched ${QE_LUX}/src unless SKIP_BUILD=1.
set -u
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
PSEUDO_DIR="${MATSIM_PSEUDO_DIR:-${QE_LUX}/pslibrary}"
P="${CPU_PREFIX:-${QE_LUX}/cpu-omp-scalapack}"
if [ "${SKIP_BUILD:-0}" != 1 ]; then
    QE_PREFIX=${P} SRC_DIR=${QE_LUX}/src NCORES=128 bash ${MATSIM_DIR}/deployments/lux/setup/build-qe-cpu-lux.sh \
        > ${P}.build.log 2>&1 || { echo "build failed, see ${P}.build.log"; tail -30 ${P}.build.log; exit 1; }
    cat ${P}/qe-build-record-cpu.txt
fi
BIN=${P}/install-cpu/bin
module reset >/dev/null 2>&1
module use ${P}/modulefiles; module load quantum-espresso/develop_omp5-cpu
lscpu | grep -E 'Model name|Thread|Core|Socket'
ldd ${BIN}/pw.x | grep -E 'scalapack|blis|flame|omp'
run() { # <tag> <ranks> <threads> [pw.x options]
    local tag=$1 n=$2 t=$3; shift 3
    local d=${QE_LUX}/perf-walloy128/${tag}
    rm -rf "$d"; mkdir -p "$d/pseudo"; cd "$d" || return
    cp ${MATSIM_DIR}/deployments/lux/benchmarks/qe-walloy128-pw.in pw.in
    for s in W Ta Mo Cr Hf; do cp ${PSEUDO_DIR}/${s}.pbe-spn-kjpaw_psl.1.0.0.UPF pseudo/; done
    local s=$(date +%s)
    OMP_NUM_THREADS=${t} OMP_PLACES=cores OMP_PROC_BIND=close \
        srun --ntasks=${n} --cpus-per-task=${t} --cpu-bind=cores "${BIN}/pw.x" -nk 8 "$@" -in pw.in > pw.out 2> pw.err
    local rc=$? e=$(date +%s)
    echo "== ${tag} ranks=${n} threads=${t} opts='$*' rc=${rc} wall=$((e-s))s"
    grep -E "^ +total energy|Threads/MPI|Number of MPI processes|K-points division|R & G space|subspace diag|PWSCF.*WALL" pw.out | tail -10
    grep -E "^ +(c_bands|sum_band|cdiaghg|h_psi|vloc_psi|cegterg|newd) +:" pw.out
    rm -rf tmp
}
run cpuomp-128x1 128 1
run cpuomp-64x2 64 2
run cpuomp-32x4 32 4
