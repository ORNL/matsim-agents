#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --job-name=qe-gport-ph
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/gport-ph-%j.out
# Validation of the GPU port patch (qe-lux-gpu-port.patch) with the executables built by the recipe
# from a clean upstream clone (recipe-check/clean), copied to release/develop_omp5-gpu-47ac73d3; results in runs/*-gport, compared with the CPU build.
set -uo pipefail
FT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests
B="${GPORT_BIN:-/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/release/develop_omp5-gpu-47ac73d3/bin}"
(cd "${B}" && sha256sum ./*.x)
mapfile -t cores < <(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
export QE_BIN_DIR="${B}" RUN_SUFFIX=-gport
rm -rf "${FT}/runs/ph-gpu-gport"
bash "${FT}/run-ph.sh" gpu "${FT}/ph-tests.txt"
python3 "${FT}/compare-ph.py" > "${FT}/comparison-ph-gport.txt"
tail -n 1 "${FT}/comparison-ph-gport.txt"
