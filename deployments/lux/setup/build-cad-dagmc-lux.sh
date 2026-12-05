#!/bin/bash
# Conda environment that turns CAD (CadQuery/OCP) into a DAGMC .h5m with gmsh + cad_to_dagmc.
# It is separate from the OpenMC DAGMC prefix on purpose: it only builds geometry, OpenMC runs in
# .hpc-build/lux/openmc-dagmc (see build-openmc-lux.sh).
# Usage:  bash deployments/lux/setup/build-cad-dagmc-lux.sh        (login node, needs internet)
# Env:    LUX_BUILD_ROOT   default <repo>/.hpc-build/lux
#         LUX_CONDA        conda executable (default: newest /sw/lux/miniforge3/*/bin/conda)
#         CAD_DAGMC_LOCKFILE  recreate the env from a previous cad-dagmc-conda-explicit.txt (no re-solve)
# Output: <LUX_BUILD_ROOT>/cad-dagmc/, cad-dagmc-conda-explicit.txt and cad-dagmc-build-record.txt next to it.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(CDPATH= cd -P -- "${SCRIPT_DIR}/../../.." && pwd -P)"
ROOT="${LUX_BUILD_ROOT:-${REPO}/.hpc-build/lux}"
PREFIX="${ROOT}/cad-dagmc"
PACKAGES=("python=3.11" cadquery gmsh python-gmsh cad_to_dagmc numpy)
CONDA_BIN="${LUX_CONDA:-$(ls -d /sw/lux/miniforge3/*/bin/conda 2>/dev/null | tail -n 1 || true)}"
[[ -n "${CONDA_BIN}" && -x "${CONDA_BIN}" ]] || { echo "no conda found: set LUX_CONDA" >&2; exit 2; }
mkdir -p "${ROOT}"
if [[ -d "${PREFIX}/conda-meta" ]]; then
    echo "${PREFIX} exists; remove it to rebuild" >&2
elif [[ -n "${CAD_DAGMC_LOCKFILE:-}" ]]; then
    [[ -f "${CAD_DAGMC_LOCKFILE}" ]] || { echo "lockfile not found: ${CAD_DAGMC_LOCKFILE}" >&2; exit 2; }
    "${CONDA_BIN}" create -y -q -p "${PREFIX}" --file "${CAD_DAGMC_LOCKFILE}"
else
    "${CONDA_BIN}" create -y -q -p "${PREFIX}" -c conda-forge --override-channels "${PACKAGES[@]}"
fi
"${CONDA_BIN}" list -p "${PREFIX}" --explicit --md5 > "${ROOT}/cad-dagmc-conda-explicit.txt"
# Import check: the env must be able to build a mesh and write a DAGMC file.
"${PREFIX}/bin/python" -I - <<'PY'
import cad_to_dagmc, cadquery, gmsh
print("cadquery", cadquery.__version__, "gmsh", gmsh.__version__)
PY
{
    echo "python=$("${PREFIX}/bin/python" --version 2>&1)"
    "${CONDA_BIN}" list -p "${PREFIX}" '^(cadquery|gmsh|python-gmsh|cad_to_dagmc|ocp|numpy)$' \
        | awk '!/^#/ {print $1 "=" $2 " (" $3 ")"}'
    echo "lockfile_sha256=$(sha256sum "${ROOT}/cad-dagmc-conda-explicit.txt" | cut -d' ' -f1)"
} | tee "${ROOT}/cad-dagmc-build-record.txt"
