#!/bin/bash
#SBATCH -J demo-sector-mc
#SBATCH -o %x-%A_%a.out
#SBATCH -e %x-%A_%a.err
#SBATCH -t 01:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus=1   # Lux only schedules GPU slices; custom -c is refused (OpenMC runs on the CPU)
#SBATCH -p batch
#SBATCH --array=1-32
# =============================================================================
# Independent-seed fixed-source transport in the generic DEMO-class sector (serial OpenMC, one task per seed).
# Each array task writes <DEMO_OUT>/seed-<n>/; merge them afterwards:
#   python3 scripts/neutronics/merge_spectra.py <DEMO_OUT> --out <DEMO_OUT>/neutron-spectrum.json
# Prerequisites (see docs/external/fusion-neutronics-model.md):
#   bash deployments/lux/setup/build-cad-dagmc-lux.sh                        # geometry env (login node)
#   OPENMC_USE_DAGMC=1 bash deployments/lux/setup/build-openmc-lux.sh        # transport env (login node)
#   <cad-dagmc>/bin/python -I scripts/neutronics/build_demo_sector.py --out <DEMO_GEOMETRY>
#
#   DEMO_GEOMETRY=<dir with dagmc.h5m> DEMO_OUT=<new dir> [DEMO_PARTICLES=20000] [DEMO_BATCHES=50] \
#     [DEMO_ARMOUR_COMPOSITION='{"W": 0.9, "Ta": 0.1}'] [DEMO_ARMOUR_DENSITY=19.3] \
#     sbatch -A <account> deployments/lux/jobs/job-demo-sector-transport-lux.sh
# =============================================================================
set -euo pipefail
: "${DEMO_GEOMETRY:?directory with dagmc.h5m and geometry.json}" "${DEMO_OUT:?output directory}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
OPENMC_ENV="${OPENMC_DAGMC_ENV:-${REPO}/.hpc-build/lux/openmc-dagmc}"
# shellcheck disable=SC1091
source "${OPENMC_ENV}/activate.sh"
export OPENMC_CROSS_SECTIONS OPENMC_CHAIN_FILE
ARMOUR=()
[[ -n "${DEMO_ARMOUR_COMPOSITION:-}" ]] && ARMOUR+=(--armour-composition "${DEMO_ARMOUR_COMPOSITION}")
[[ -n "${DEMO_ARMOUR_DENSITY:-}" ]] && ARMOUR+=(--armour-density "${DEMO_ARMOUR_DENSITY}")
python -I "${REPO}/scripts/neutronics/run_demo_sector.py" --geometry "${DEMO_GEOMETRY}" \
    --out "${DEMO_OUT}/seed-${SLURM_ARRAY_TASK_ID}" --seed "${SLURM_ARRAY_TASK_ID}" \
    --particles "${DEMO_PARTICLES:-20000}" --batches "${DEMO_BATCHES:-50}" "${ARMOUR[@]}"
