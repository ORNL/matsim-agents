#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus-per-node=2
#SBATCH --time=00:20:00
#SBATCH --job-name=qe-feature-pools
#SBATCH --output=%x-%j.out

# Runs representative feature tests with two k-point pools, one MPI rank per GPU.
set -uo pipefail
MATSIM_DIR="${MATSIM_DIR:-${SLURM_SUBMIT_DIR:-$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)}}"
QE_LUX="${QE_LUX:-${MATSIM_DIR}/external/quantum-espresso/lux}"
ROOT=${QE_LUX}
FT="${ROOT}/feature-tests"
module reset
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
export OMP_NUM_THREADS=1 OMP_TARGET_OFFLOAD=MANDATORY ESPRESSO_PSEUDO="${FT}/pseudo"
# POOLS_MODE=cpu runs the CPU reference build with the same two-pool layout.
mode="${POOLS_MODE:-gpu}"
if [[ "${mode}" == cpu ]]; then
    PW="${ROOT}/release/develop_omp5-cpu-47ac73d3/bin/pw.x"
else
    PW="${GPU_PW:-${ROOT}/release/develop_omp5-gpu-47ac73d3/bin/pw.x}"
fi
while read -r dir input; do
    run="${FT}/runs/${mode}-pools${RUN_SUFFIX:-}/${dir}/${input%.in}"
    rm -rf "${run}"
    mkdir -p "${run}"
    cd "${run}" || exit 1
    cp "${ROOT}/src/test-suite/${dir}/${input}" .
    export ESPRESSO_TMPDIR="${run}/tmp"
    srun --ntasks=2 --gpus-per-task=1 "${PW}" -nk 2 -in "${input}" < /dev/null > out 2> err
    status=$?
    rm -rf "${run}/tmp"
    single="${POOLS_REF:-${FT}/runs/${mode}}/${dir}/${input%.in}/out"
    last() { for key in '^!' 'Total force' 'P='; do grep -E "${key}" "$1" | tail -n 1; done | awk '{printf "%s ", $0}' | tr -s ' '; }
    printf '%s/%s exit=%s\n  pools:  %s\n  single: %s\n' "${dir}" "${input}" "${status}" "$(last out)" "$(last "${single}")"
# pw_hse/hse-si222.in is left out: QE stops it with pools (no hybrid-functional stress with npool > 1).
done <<'TESTS'
pw_uspp uspp.in
pw_pawatom paw-vcbfgs.in
pw_lsda lsda.in
pw_lda+U lda+U_force_stress_ortho.in
pw_uspp uspp-hyb-k.in
pw_noncolin noncolin.in
pw_spinorbit spinorbit-paw.in
TESTS
