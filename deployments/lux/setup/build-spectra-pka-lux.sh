#!/bin/bash
# Build SPECTRA-PKA (serial Fortran) on a Lux LOGIN node, confined to <repo>/.hpc-build/lux/.
# Validated on Lux with gfortran 14.4.0: smoke-test ZR.indexes identical to upstream (see docs/external/spectra-pka.md).
# Lux ships gfortran under /sw/lux/gcc/<ver>/bin but the gcc module does not put it on PATH, so this wrapper
# resolves it (SPECTRA_PKA_FC, else gfortran on PATH, else the Lux toolchain below) and the common builder
# adds its lib64 to LD_LIBRARY_PATH for the smoke test.
#
# usage: [SPECTRA_PKA_FC=<gfortran>] bash deployments/lux/setup/build-spectra-pka-lux.sh
# Needs internet for the clone, so run it on a login node. No allocation is required.
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(CDPATH= cd -P -- "${SCRIPT_DIR}/../../.." && pwd -P)"
LUX_GFORTRAN="${LUX_GFORTRAN:-/sw/lux/gcc/14.4.0/bin/gfortran}"

if [[ -z "${SPECTRA_PKA_FC:-}" ]]; then
    if command -v gfortran >/dev/null 2>&1; then
        SPECTRA_PKA_FC="$(command -v gfortran)"
    elif [[ -x "${LUX_GFORTRAN}" ]]; then
        SPECTRA_PKA_FC="${LUX_GFORTRAN}"
    else
        echo "No gfortran: set SPECTRA_PKA_FC (or LUX_GFORTRAN) to a gfortran path" >&2
        exit 2
    fi
fi
export SPECTRA_PKA_FC
export SPECTRA_PKA_DIR="${SPECTRA_PKA_DIR:-${REPO}/.hpc-build/lux/SPECTRA-PKA}"
export SPECTRA_PKA_SMOKE_DIR="${SPECTRA_PKA_SMOKE_DIR:-${REPO}/.hpc-build/lux/spectra-pka-smoke}"
exec bash "${SCRIPT_DIR}/../../common/setup/build-spectra-pka.sh"
