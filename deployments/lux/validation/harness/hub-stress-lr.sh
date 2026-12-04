#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --job-name=qe-hub-stress-lr
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/hub-stress-lr-%j.out

# Validates the development GPU build (build-gpu/bin) with the Hubbard stress and the Hubbard
# linear-response terms on the device: the 17 pw_lda+U inputs into runs/gpu-${1:-hubslr}, the hp.x suites
# and the DFT+U phonon suites into runs/<tag>-gpu-${1:-hubslr}, each compared with the CPU build.
set -uo pipefail
FT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests
export GPU_BIN="${GPU_BIN:-${FT}/../build-gpu/bin}" RUN_SUFFIX="-${1:-hubslr}"
(cd "${GPU_BIN}" && sha256sum ./pw.x ./ph.x ./hp.x)
rm -rf "${FT}"/runs/{hp,phtools}-gpu-${1:-hubslr} "${FT}"/runs/gpu-${1:-hubslr}
mapfile -t cores < <(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
SLURM_CPU_BIND="map_cpu:${cores[2]}" bash "${FT}/run-chain.sh" hp gpu "${FT}/hp-tests.txt" > "${FT}/${1:-hubslr}-hp.log" 2>&1 &
SLURM_CPU_BIND="map_cpu:${cores[6]}" bash "${FT}/run-chain.sh" phtools gpu "${FT}/phU-tests.txt" > "${FT}/${1:-hubslr}-phU.log" 2>&1 &
SLURM_CPU_BIND="map_cpu:${cores[10]}" bash "${FT}/hub-dev-run.sh" gpu-${1:-hubslr} "${FT}/hub-pw-tests.txt" > "${FT}/${1:-hubslr}-pw.log" 2>&1 &
wait
echo "== pw.x DFT+U (energy, forces, stress)"
python3 "${FT}/hub-dev-compare.py" gpu-${1:-hubslr} "${FT}/hub-pw-tests.txt" | cut -c 1-260
echo "== hp"
CHAIN_SUBJECT=gpu-${1:-hubslr} python3 "${FT}/compare-chain.py" hp "${FT}/hp-tests.txt" | cut -c 1-260
echo "== DFT+U phonons"
CHAIN_SUBJECT=gpu-${1:-hubslr} python3 "${FT}/compare-chain.py" phtools "${FT}/phU-tests.txt" | cut -c 1-260
