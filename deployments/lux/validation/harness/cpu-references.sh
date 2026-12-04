#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --job-name=qe-cpu-references
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/cpu-references-%j.out
# CPU reference runs (release/develop_omp5-cpu-47ac73d3) that gport-pw/ph/chains/neb.sh and gpsi-fix.sh
# compare the GPU executables with: runs/cpu, ph-cpu, pp-cpu, phtools-cpu, hp-cpu, cpu-r2, cpu-nk2, cpu-pools.
# Same commands and rank layouts as the GPU scripts, with the CPU build. Run it once, before them.
set -uo pipefail
ROOT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux
FT="${ROOT}/feature-tests"
mapfile -t cores < <(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
(cd "${ROOT}/release/develop_omp5-cpu-47ac73d3/bin" && sha256sum ./*.x)
rm -rf "${FT}"/runs/{cpu,ph-cpu,pp-cpu,phtools-cpu,hp-cpu,cpu-r2,cpu-nk2,cpu-pools}
# pw.x test-suite inputs (also the reference of gpsi-fix.sh and hub-dev-compare.py)
bash "${FT}/run-tests.sh" cpu "${SLURM_JOB_ID}" "${FT}/tests.txt"
TEST_CHAIN=1 bash "${FT}/run-tests.sh" cpu "${SLURM_JOB_ID}" "${FT}/tests-chain.txt"
rm -rf "${FT}"/runs/cpu/*/tmp-chain
# phonon chains
bash "${FT}/run-ph.sh" cpu "${FT}/ph-tests.txt"
# multi-program chains: post-processing, phonon tools, hp.x, DFT+U phonons (phU into phtools-cpu as well)
SLURM_CPU_BIND="map_cpu:${cores[14]}" SUITE_SRC="${FT}/pp-suites" bash "${FT}/run-chain.sh" pp cpu "${FT}/pp-tests.txt"
bash "${FT}/run-chain.sh" phtools cpu "${FT}/phtools-tests.txt"
bash "${FT}/run-chain.sh" phtools cpu "${FT}/phU-tests.txt"
bash "${FT}/run-chain.sh" hp cpu "${FT}/hp-tests.txt"
# pw_lda+U on two ranks, without pools and with -nk 2 (as cpu-r2-ref.sh)
grep -v gamma "${FT}/hub-pw-tests.txt" > "${FT}/hub-pw-tests-k.txt"
export DEV_BIN="${ROOT}/release/develop_omp5-cpu-47ac73d3/bin" DEV_CPU=1
SLURM_CPU_BIND="map_cpu:${cores[2]},${cores[3]}" DEV_RANKS=2 bash "${FT}/hub-dev-run.sh" cpu-r2 "${FT}/hub-pw-tests.txt"
SLURM_CPU_BIND="map_cpu:${cores[6]},${cores[7]}" DEV_RANKS=2 DEV_PAR_ARGS="-nk 2" bash "${FT}/hub-dev-run.sh" cpu-nk2 "${FT}/hub-pw-tests-k.txt"
# two k-point pools
POOLS_MODE=cpu bash "${FT}/pools-check.sh"
ls "${FT}/runs"
