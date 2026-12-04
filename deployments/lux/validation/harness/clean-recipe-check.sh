#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:45:00
#SBATCH --job-name=qe-clean-recipe
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/clean-recipe-%j.out

# Builds pw.x, neb.x, and ph.x from scratch with the repository recipe into a separate prefix,
# then checks one SCF, one NEB, and one phonon run with those executables.
set -uo pipefail
REPO=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents
ROOT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux
FT="${ROOT}/feature-tests"
CLEAN="${ROOT}/clean-check"
rm -rf "${CLEAN}"
start=$(date +%s)
QE_PREFIX="${CLEAN}" SRC_DIR="${ROOT}/src" NCORES=16 srun --ntasks=1 --cpus-per-task=16 \
    bash "${REPO}/deployments/lux/setup/build-qe-gpu-lux.sh" > "${FT}/clean-recipe-build.log" 2>&1
echo "recipe exit=$? build seconds=$(( $(date +%s) - start ))"
grep -E 'patch|Build complete|ERROR' "${FT}/clean-recipe-build.log"
cat "${CLEAN}/qe-build-record.txt"

module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 OMP_TARGET_OFFLOAD=MANDATORY ESPRESSO_PSEUDO="${FT}/pseudo"
BIN="${CLEAN}/install-gpu/bin"
run="${CLEAN}/runs"
mkdir -p "${run}/pw" "${run}/neb" "${run}/suite/ph"
ln -sfn "${FT}/pseudo" "${run}/pseudo"

cd "${run}/pw" && cp "${ROOT}/smoke-test/scf-tight.in" scf.in && cp "${ROOT}/smoke-test/Si.pz-vbc.UPF" . \
    && srun --ntasks=1 --gpus-per-task=1 "${BIN}/pw.x" -in scf.in < /dev/null > out 2> err
echo "pw.x exit=$? $(grep -E '^!|P=' out | tr -s ' ' | tr '\n' ';')"

cd "${run}/neb" && cp "${ROOT}/src/NEB/examples/neb1.in" neb.in \
    && ESPRESSO_TMPDIR="${run}/neb/tmp" srun --ntasks=1 --gpus-per-task=1 "${BIN}/neb.x" -in neb.in < /dev/null > out 2> err
echo "neb.x exit=$? $(grep -E 'activation energy \(->\)|convergence achieved' out | tail -n 2 | tr -s ' ' | tr '\n' ';')"

cd "${run}/suite/ph" && cp "${ROOT}/src/test-suite/ph_base/si.scf.in" "${ROOT}/src/test-suite/ph_base/si.phG.in" . \
    && srun --ntasks=1 --gpus-per-task=1 "${BIN}/pw.x" -in si.scf.in < /dev/null > scf.out 2> scf.err \
    && srun --ntasks=1 --gpus-per-task=1 "${BIN}/ph.x" -in si.phG.in < /dev/null > ph.out 2> ph.err
echo "ph.x exit=$? $(grep -E 'freq \(    [46]\)' ph.out | tr -s ' ' | tr '\n' ';')"

# Tight-convergence check of the two CG-solver inputs with the installed (not the clean) executables.
for case in pw_uspp/uspp-cg pw_lsda/lsda-cg; do
    name="$(basename "${case}")"
    for mode in gpu cpu; do
        dir="${run}/cg/${name}-${mode}"
        mkdir -p "${dir}" && cd "${dir}" || exit 1
        sed -E "s/^( *diagonalization *= *.cg.*)$/\1\n    conv_thr=1.0d-11/" "${ROOT}/src/test-suite/${case}.in" > in
        if [[ "${mode}" == gpu ]]; then
            srun --ntasks=1 --gpus-per-task=1 "${ROOT}/install-gpu/bin/pw.x" -in in < /dev/null > out 2> err
        else
            srun --ntasks=1 "${ROOT}/build-cpu-ref/bin/pw.x" -in in < /dev/null > out 2> err
        fi
        echo "${name} ${mode}: $(grep -E 'the Fermi energy|^!' out | tail -n 2 | tr -s ' ' | tr '\n' ';')"
    done
done
