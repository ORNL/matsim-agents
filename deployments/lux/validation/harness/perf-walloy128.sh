#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --job-name=qe-perf-walloy128
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/perf-walloy128-%j.out
# deployments/lux/benchmarks/qe-walloy128-pw.in on 8 GPUs (-nk 8), three SCF iterations, with
# the previous release GPU build (no GPU port patch) and the recipe build with the patch
# (rocSOLVER on, then QE_ROCSOLVER=0).
set -u
R=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents
L=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux
module reset >/dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
run() { # <tag> <bin dir> [env...]
    local tag=$1 bin=$2; shift 2
    local d=${L}/perf-walloy128/${tag}
    rm -rf "$d"; mkdir -p "$d/pseudo"; cd "$d" || return
    cp ${R}/deployments/lux/benchmarks/qe-walloy128-pw.in pw.in
    for s in W Ta Mo Cr Hf; do cp /lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/pslibrary-1.0.0-pbe-paw/${s}.pbe-spn-kjpaw_psl.1.0.0.UPF pseudo/; done
    sha256sum "${bin}/pw.x"
    ( while true; do rocm-smi --showuse --csv 2>/dev/null | grep -E '^card'; sleep 5; done ) > gpu_use.log &
    local smi=$! s=$(date +%s)
    env "$@" GPUS_PER_NODE=8 PW_BIN=${bin}/pw.x OMP_NUM_THREADS=1 \
        bash ${R}/deployments/lux/launchers/run-pw-gpu-lux.sh pw.in -nk 8 > pw.out 2> pw.err
    local rc=$? e=$(date +%s); kill $smi
    echo "== ${tag} rc=${rc} wall=$((e-s))s avgGPU=$(awk -F, '/^card/{s+=$2;n++} END{if(n) printf "%.1f", s/n}' gpu_use.log)%"
    grep -E "^ +total energy|estimated scf|number of k points|Kohn-Sham states|PWSCF.*WALL" pw.out | tail -7
    grep -E "^ +(c_bands|sum_band|cdiaghg|usnldiag|g_psi|init_us_2|newd|h_psi|s_psi|vloc_psi|cegterg) +:" pw.out
    rm -rf tmp
}
[[ "${SKIP_STOCK:-1}" == 1 ]] || run stock ${L}/release/develop_omp5-gpu-56e1d619/bin
run gport "${GPORT_BIN:-${L}/release/develop_omp5-gpu-47ac73d3/bin}"
run gport-norocsolver "${GPORT_BIN:-${L}/release/develop_omp5-gpu-47ac73d3/bin}" QE_ROCSOLVER=0
