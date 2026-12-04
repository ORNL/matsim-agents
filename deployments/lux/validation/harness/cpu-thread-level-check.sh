#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --job-name=qe-cpu-thread-level
#SBATCH --output=%x-%j.out
# The OpenMP + ScaLAPACK CPU build and Open MPI's thread level. Si64 SCF (smoke-test/si64-scf.in,
# 4x4x4 k-points) on 128 ranks, with ScaLAPACK forced (-nd 16 / -nd 4) and without it, once at the
# MPI_THREAD_MULTIPLE QE requests and once with OMPI_MPI_THREAD_LEVEL=serialized (the CPU
# modulefile's setting). Expected: the ScaLAPACK runs at "multiple" exit 134 or 143 with
# "Assertion `0 == ret' failed" from mca_pml_ucx_cleanup on the non-root grid ranks; the serial
# diagonalization at "multiple" and everything at "serialized" exit 0; all energies -507.12156924 Ry.
# The job exits nonzero if any run that should exit 0 does not, or has no energy.
# CPU_PREFIX: the CPU build (default ${QE_LUX}/cpu-omp-scalapack, as perf-walloy128-cpu.sh builds it).
set -u
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
P="${CPU_PREFIX:-${QE_LUX}/cpu-omp-scalapack}"
SMOKE="${MATSIM_DIR}/deployments/lux/validation/smoke-test"
module reset >/dev/null 2>&1
module use ${P}/modulefiles; module load quantum-espresso/develop_omp5-cpu
echo "modulefile sets OMPI_MPI_THREAD_LEVEL=${OMPI_MPI_THREAD_LEVEL:-<unset>}"
bad=0
t() { # <tag> <thread level> <must pass: 1/0> <ranks> <threads> [pw.x options]
    local tag=$1 level=$2 must=$3 n=$4 th=$5; shift 5
    local d=${QE_LUX}/cpu-thread-level/${tag}; rm -rf "$d"; mkdir -p "$d"; cd "$d" || return
    cp ${SMOKE}/Si.pz-vbc.UPF .; sed '/^K_POINTS/{n;s/.*/  4 4 4 1 1 1/}' ${SMOKE}/si64-scf.in > si64-scf.in
    OMPI_MPI_THREAD_LEVEL=${level} OMP_NUM_THREADS=${th} timeout 600 \
        srun -n ${n} -c ${th} --cpu-bind=cores ${P}/install-cpu/bin/pw.x "$@" -in si64-scf.in > pw.out 2> pw.err
    local rc=$?
    printf '%-18s rc=%-3s aborts=%-3s %s | %s\n' "${tag}" "${rc}" "$(grep -c 'Assertion' pw.err)" \
        "$(grep -m1 -E 'scalapack distributed|serial algorithm' pw.out | sed 's/^ *//')" "$(grep '^!' pw.out)"
    if [ "${must}" = 1 ] && { [ "${rc}" != 0 ] || ! grep -q '^!' pw.out; }; then
        echo "FAIL ${tag}: expected exit 0 with a total energy"; bad=$((bad+1))
    fi
    rm -rf "$d"/*.save
}
for level in multiple serialized; do
    must=$([ ${level} = serialized ] && echo 1 || echo 0)
    t ${level}-nd16   ${level} ${must} 128 1 -nk 8 -nd 16
    t ${level}-nd4    ${level} ${must} 128 1 -nk 8 -nd 4
    t ${level}-64x2   ${level} ${must} 64 2  -nk 4 -nd 16
    t ${level}-serial ${level} 1       128 1 -nk 8
done
[ "${bad}" -eq 0 ] || { echo "${bad} run(s) failed"; exit 1; }
echo "all runs that must pass exited 0"
