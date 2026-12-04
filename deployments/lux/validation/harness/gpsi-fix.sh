#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --job-name=qe-gpsi-fix
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/gpsi-fix-%j.out
# g_psi npol=2 mapping fix: incremental pw.x build in port/build-gpu, then the 8 noncollinear/spin-orbit
# cases that failed in 459788 plus 4 collinear controls; results in runs/gpu-gpsifix.
set -uo pipefail
L=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux
FT="${L}/feature-tests"
module reset > /dev/null 2>&1
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3
start=$(date +%s)
[[ "${SKIP_BUILD:-0}" == 1 ]] || srun --ntasks=1 --cpus-per-task=32 cmake --build "${L}/port/build-gpu" --target pw -j 32 > "${FT}/gpsi-fix-build.log" 2>&1 || { echo "build failed"; tail -30 "${FT}/gpsi-fix-build.log"; exit 1; }
echo "build seconds=$(( $(date +%s) - start ))"
PW="${GPU_PW:-${L}/port/build-gpu/bin/pw.x}"; ls -l "${PW}"   # GPU_PW + SKIP_BUILD=1: test an installed pw.x
export GPU_PW="${PW}" RUN_SUFFIX=-gpsifix
rm -rf "${FT}/runs/gpu-gpsifix"
bash "${FT}/run-tests.sh" gpu "${SLURM_JOB_ID}" "${FT}/gpsi-fix-tests.txt"
python3 "${FT}/compare.py" "${FT}/gpsi-fix-tests.txt" > "${FT}/comparison-gpsifix.txt"
cat "${FT}/comparison-gpsifix.txt"
