#!/usr/bin/env bash
# Build Quantum ESPRESSO CPU-only on Lux from the same pinned, patched source as the GPU build.
#
# Provides the tools that have no GPU code (q2r.x, matdyn.x, dynmat.x, epw.x) and CPU builds of
# the GPU executables, to check new feature combinations against. Run build-qe-gpu-lux.sh with
# PREPARE_ONLY=1 on a login node first if the sources are not there yet; the same overrides apply.
#
#   bash deployments/lux/setup/build-qe-cpu-lux.sh
#
# Output: external/quantum-espresso/lux/install-cpu/bin, qe-build-record-cpu.txt, and the
# modulefile modulefiles/quantum-espresso/develop_omp5-cpu.lua.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QE_FLAVOR=cpu exec bash "${SCRIPT_DIR}/build-qe-gpu-lux.sh"
