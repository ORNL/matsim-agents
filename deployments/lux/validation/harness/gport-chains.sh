#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --job-name=qe-gport-chains
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/gport-chains-%j.out
# Validation of the GPU port patch (qe-lux-gpu-port.patch) with the executables built by the recipe
# from a clean upstream clone (recipe-check/clean), copied to release/develop_omp5-gpu-47ac73d3; results in runs/*-gport, compared with the CPU build.
set -uo pipefail
FT=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests
B="${GPORT_BIN:-/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/release/develop_omp5-gpu-47ac73d3/bin}"
(cd "${B}" && sha256sum ./*.x)
mapfile -t cores < <(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
export GPU_BIN="${B}" DEV_BIN="${B}"
# one rank: hp.x suites, DFT+U phonons, 17 pw_lda+U inputs (hub-stress-lr.sh), and the pp and phtools chains
SLURM_CPU_BIND="map_cpu:${cores[14]}" SUITE_SRC="${FT}/pp-suites" TRACE_PROGRAMS="pw pp dos projwfc bands" RUN_SUFFIX=-gport \
    bash "${FT}/run-chain.sh" pp gpu "${FT}/pp-tests.txt" > "${FT}/gport-pp.log" 2>&1 &
bash "${FT}/hub-stress-lr.sh" gport
# after hub-stress-lr.sh: it deletes runs/phtools-gpu-gport (its DFT+U phonon suites go there too)
SLURM_CPU_BIND="map_cpu:${cores[18]}" RUN_SUFFIX=-gport \
    bash "${FT}/run-chain.sh" phtools gpu "${FT}/phtools-tests.txt" > "${FT}/gport-phtools.log" 2>&1 &
# two ranks on two GPUs: pw_lda+U without pools and with -nk 2, compared with the CPU build of the same layout
grep -v gamma "${FT}/hub-pw-tests.txt" > "${FT}/hub-pw-tests-k.txt"
rm -rf "${FT}"/runs/gpu-gport-{r2,nk2}
SLURM_CPU_BIND="map_cpu:${cores[10]},${cores[11]}" DEV_RANKS=2 bash "${FT}/hub-dev-run.sh" gpu-gport-r2 "${FT}/hub-pw-tests.txt" > "${FT}/gport-r2-pw.log" 2>&1
SLURM_CPU_BIND="map_cpu:${cores[10]},${cores[11]}" DEV_RANKS=2 DEV_PAR_ARGS="-nk 2" bash "${FT}/hub-dev-run.sh" gpu-gport-nk2 "${FT}/hub-pw-tests-k.txt" >> "${FT}/gport-r2-pw.log" 2>&1
wait
echo "== pw.x DFT+U, 2 ranks, no pools (vs cpu-r2)"
python3 "${FT}/hub-dev-compare.py" gpu-gport-r2 "${FT}/hub-pw-tests.txt" cpu-r2 | cut -c 1-260
echo "== pw.x DFT+U, 2 ranks, -nk 2 (vs cpu-nk2)"
python3 "${FT}/hub-dev-compare.py" gpu-gport-nk2 "${FT}/hub-pw-tests-k.txt" cpu-nk2 | cut -c 1-260
for tag in pp phtools; do
    echo "== ${tag}"
    CHAIN_SUBJECT=gpu-gport python3 "${FT}/compare-chain.py" "${tag}" "${FT}/${tag}-tests.txt" | tail -n 3 | cut -c 1-260
done
