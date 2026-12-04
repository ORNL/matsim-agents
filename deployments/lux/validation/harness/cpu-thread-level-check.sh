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
# "Assertion `0 == ret' failed" from mca_pml_ucx_cleanup on the non-root grid ranks; everything
# at "serialized" exits 0; all energies -507.12156924 Ry.
# CPU_PREFIX: the CPU build (default ${QE_LUX}/cpu-omp-scalapack, as perf-walloy128-cpu.sh builds it).
set -u
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
P="${CPU_PREFIX:-${QE_LUX}/cpu-omp-scalapack}"
SMOKE="${MATSIM_DIR}/deployments/lux/validation/smoke-test"
module reset >/dev/null 2>&1
module use ${P}/modulefiles; module load quantum-espresso/develop_omp5-cpu
echo "modulefile sets OMPI_MPI_THREAD_LEVEL=${OMPI_MPI_THREAD_LEVEL:-<unset>}"
t() { # <tag> <thread level> <ranks> <threads> [pw.x options]
    local tag=$1 level=$2 n=$3 th=$4; shift 4
    local d=${QE_LUX}/cpu-thread-level/${tag}; rm -rf "$d"; mkdir -p "$d"; cd "$d" || return
    cp ${SMOKE}/Si.pz-vbc.UPF .; sed '/^K_POINTS/{n;s/.*/  4 4 4 1 1 1/}' ${SMOKE}/si64-scf.in > si64-scf.in
    OMPI_MPI_THREAD_LEVEL=${level} OMP_NUM_THREADS=${th} timeout 600 \
        srun -n ${n} -c ${th} --cpu-bind=cores ${P}/install-cpu/bin/pw.x "$@" -in si64-scf.in > pw.out 2> pw.err
    local rc=$?
    printf '%-18s rc=%-3s aborts=%-3s %s | %s\n' "${tag}" "${rc}" "$(grep -c 'Assertion' pw.err)" \
        "$(grep -m1 -E 'scalapack distributed|serial algorithm' pw.out | sed 's/^ *//')" "$(grep '^!' pw.out)"
    rm -rf "$d"/*.save
}
t multiple-nd16     multiple   128 1 -nk 8 -nd 16
t serialized-nd16   serialized 128 1 -nk 8 -nd 16
t serialized-nd4    serialized 128 1 -nk 8 -nd 4
t serialized-64x2   serialized 64 2  -nk 4 -nd 16
t serialized-serial serialized 128 1 -nk 8
