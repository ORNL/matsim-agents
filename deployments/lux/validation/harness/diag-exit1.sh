#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --job-name=qe-diag-exit1
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/diag-exit1-%j.out
# Follow-up on the two exit=1 cases of gport-neb (459791):
#  si-vacancy: neb-si-vacancy.in stops after nstep_path=6 unconverged (neb.x STOP 1); rerun with 60 steps.
#  hse-si222 with -nk 2: QE refuses stress for hybrids with pools (setup.f90); rerun without tstress.
set -uo pipefail
ROOT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux
FT="${ROOT}/feature-tests"
B=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/release/develop_omp5-gpu-47ac73d3/bin
export NEB_BIN="${B}/neb.x" RUN_SUFFIX=-diag
bash "${FT}/run-neb.sh" gpu si-vacancy-conv "${FT}/neb-si-vacancy-conv.in" 1
bash "${FT}/run-neb.sh" cpu si-vacancy-conv "${FT}/neb-si-vacancy-conv.in" 8
module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 ESPRESSO_PSEUDO="${FT}/pseudo"
for v in gpu-nk2 gpu-nk1 cpu-nk2 cpu-nk1; do
    run="${FT}/runs/hse-diag/${v}"; rm -rf "${run}"; mkdir -p "${run}"; cd "${run}" || exit 1
    cp "${FT}/hse-si222-nostress.in" in; export ESPRESSO_TMPDIR="${run}/tmp"
    case "${v}" in
        gpu-nk2) OMP_TARGET_OFFLOAD=MANDATORY srun --overlap --ntasks=2 --gpus-per-task=1 "${B}/pw.x" -nk 2 -in in ;;
        gpu-nk1) OMP_TARGET_OFFLOAD=MANDATORY srun --overlap --ntasks=1 --gpus-per-task=1 "${B}/pw.x" -in in ;;
        cpu-nk2) srun --overlap --ntasks=2 "${ROOT}/release/develop_omp5-cpu-47ac73d3/bin/pw.x" -nk 2 -in in ;;
        cpu-nk1) srun --overlap --ntasks=1 "${ROOT}/release/develop_omp5-cpu-47ac73d3/bin/pw.x" -in in ;;
    esac < /dev/null > out 2> err
    printf 'hse-si222-nostress %-8s exit=%s %s\n' "${v}" "$?" "$(grep -E '^!!|est. exchange|PWSCF.*WALL' out | tail -n 3 | tr -s ' ' | tr '\n' ';')"
    rm -rf "${run}/tmp"
done
