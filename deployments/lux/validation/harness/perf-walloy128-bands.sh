#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=8
#SBATCH --time=03:00:00
#SBATCH --job-name=qe-perf-walloy128-bands
#SBATCH --output=%x-%j.out
# bands.x on the W-alloy 128-atom cell (deployments/lux/benchmarks/qe-walloy128-pw.in, point group
# C_1). Converged SCF and a band run (Gamma-X-M-Gamma-R, 21 k-points) with the GPU release on 8 GPUs,
# then bands.x with lsym=.true. (the default) on 1 GPU, 1 CPU rank and 16 CPU ranks, and with
# lsym=.false. on 1 and 16 CPU ranks. Every filband must equal the 1-rank lsym=.true. one.
# Measured (jobs 461048, 461176): lsym=.true. 829 s (GPU) / 824 s (1 rank) / 2356 s (16 ranks);
# lsym=.false. 232 s (1 rank) / 59 s (16 ranks). The job exits nonzero on a failed step or a
# differing band file.
set -u
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
PSEUDO_DIR="${MATSIM_PSEUDO_DIR:-${QE_LUX}/pslibrary}"
GPU="${GPU_BIN:-${QE_LUX}/release/develop_omp5-gpu-47ac73d3/bin}"
CPU="${CPU_BIN:-${QE_LUX}/release/develop_omp5-cpu-47ac73d3/bin}"
LAUNCH=${MATSIM_DIR}/deployments/lux/launchers/run-pw-gpu-lux.sh
D=${QE_LUX}/perf-walloy128-bands; rm -rf "$D"; mkdir -p "$D/pseudo"; cd "$D" || exit 1
for s in W Ta Mo Cr Hf; do cp ${PSEUDO_DIR}/${s}.pbe-spn-kjpaw_psl.1.0.0.UPF pseudo/; done
B=${MATSIM_DIR}/deployments/lux/benchmarks/qe-walloy128-pw.in
sed -e '/disk_io/d' -e 's/electron_maxstep = 3/electron_maxstep = 100/' -e 's/conv_thr = 1.0d-10/conv_thr = 1.0d-8/' $B > scf.in
sed -e "s/'scf'/'bands'/" -e '/^K_POINTS/,$d' scf.in > bands.in
printf 'K_POINTS crystal_b\n5\n0 0 0 5\n0.5 0 0 5\n0.5 0.5 0 5\n0 0 0 5\n0.5 0.5 0.5 1\n' >> bands.in
for lsym in true false; do
    printf "&bands\n  prefix='walloy128', outdir='./tmp', filband='walloy128.bands', lsym=.%s.\n/\n" ${lsym} > bandspp-${lsym}.in
done
bad=0
step() { # <tag> <cmd...>
    local tag=$1; shift; local s=$(date +%s)
    "$@" > ${tag}.out 2> ${tag}.err; local rc=$? e=$(date +%s)
    [ ${rc} -eq 0 ] || bad=$((bad+1))
    echo "== ${tag} rc=${rc} wall=$((e-s))s | $(grep -E '(PWSCF|BANDS) +:' ${tag}.out | sed 's/  */ /g')"
}
gpu() { local n=$1 exe=$2; shift 2; env QE_EXE=${exe} PW_BIN=${GPU}/${exe} GPUS_PER_NODE=${n} OMP_NUM_THREADS=1 bash ${LAUNCH} "$@"; }
cpu() { local n=$1 exe=$2; shift 2; env OMP_NUM_THREADS=1 srun -n ${n} --cpu-bind=cores ${CPU}/${exe} "$@"; }
module reset >/dev/null 2>&1
step scf   gpu 8 pw.x scf.in -nk 8
grep -E '^!|convergence has been achieved' scf.out
step bands gpu 8 pw.x bands.in -nk 8
grep -E 'number of k points|Kohn-Sham states' bands.out
grep -E 'No symmetry|Sym. Ops' scf.out | head -1
step bandspp-gpu1 gpu 1 bands.x bandspp-true.in; cp walloy128.bands walloy128.bands.gpu1
module reset >/dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
for lsym in true false; do
    for n in 1 16; do
        step bandspp-${lsym}-cpu${n} cpu ${n} bands.x -in bandspp-${lsym}.in
        cp walloy128.bands walloy128.bands.${lsym}-cpu${n}
    done
done
for f in gpu1 true-cpu16 false-cpu1 false-cpu16; do
    if cmp -s walloy128.bands.true-cpu1 walloy128.bands.${f}; then echo "band file ${f} == true-cpu1"
    else echo "band file ${f} differs from true-cpu1"; bad=$((bad+1)); fi
done
[ "${bad}" -eq 0 ] || { echo "${bad} failure(s)"; exit 1; }
echo "all steps exited 0 and all band files agree"
