#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:50:00
#SBATCH --job-name=qe-gport-neb
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/gport-neb-%j.out
# Validation of the GPU port patch (qe-lux-gpu-port.patch) with the executables built by the recipe
# from a clean upstream clone (recipe-check/clean), copied to release/develop_omp5-gpu-47ac73d3; results in runs/*-gport, compared with the CPU build.
set -uo pipefail
FT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests
B="${GPORT_BIN:-/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/release/develop_omp5-gpu-47ac73d3/bin}"
(cd "${B}" && sha256sum ./*.x)
mapfile -t cores < <(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
E=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/src/NEB/examples
export NEB_BIN="${B}/neb.x" GPU_PW="${B}/pw.x" RUN_SUFFIX=-gport
rm -rf "${FT}/runs/neb-gpu-gport"
for case in neb0 neb1 neb2; do bash "${FT}/run-neb.sh" gpu "${case}" "${E}/${case}.in" 1; done
bash "${FT}/run-neb.sh" gpu si-vacancy "${FT}/neb-si-vacancy.in" 1
bash "${FT}/run-neb.sh" gpu kpoints "${FT}/neb-kpoints.in" 1
bash "${FT}/run-neb.sh" gpu neb1-2gpu-images "${E}/neb1.in" 2 -ni 2
bash "${FT}/run-neb.sh" gpu si-vacancy-2gpu-images "${FT}/neb-si-vacancy.in" 2 -ni 2
echo "== silicon checks"
bash "${FT}/silicon-check.sh"
echo "== 8 inputs, -nk 2 on 2 GPUs (pools vs CPU build with -nk 2)"
POOLS_REF="${FT}/runs/cpu-pools" bash "${FT}/pools-check.sh"
