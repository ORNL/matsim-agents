#!/bin/bash
# Build OpenMC on a Lux LOGIN node with every artifact under <repo>/.hpc-build/lux/openmc/:
#   src/ (clone and C++ build), venv/ (Python environment), data/ (cross sections, chain) and activate.sh.
# Lux counterpart of build-openmc-frontier.sh. Validated on Lux (login node, GCC 14.4.0, Python 3.11, Co-59
# activation check PASS).
# HDF5: the Lux hdf5/1.14.6 module is built with MPI; OpenMC refuses a parallel HDF5 unless it is itself built with
# MPI, and this build is serial. So when OPENMC_HDF5_ROOT is unset, a serial HDF5 1.14 is installed from conda-forge
# into .hpc-build/lux/hdf5-serial (login node, needs internet). A prefix you pass is checked and rejected if parallel.
# DAGMC (CAD geometry, opt-in with OPENMC_USE_DAGMC=1): a second, separate build. conda-forge's serial DAGMC 3.2.4, MOAB
# 5.7, HDF5 1.14 and Eigen (headers DAGMC's CMake config needs) go into .hpc-build/lux/dagmc; OpenMC is built against that
# prefix (one HDF5 for OpenMC, MOAB and DAGMC) in src/build-dagmc, with its own venv, activate.sh and build record under
# .hpc-build/lux/openmc-dagmc. The default build, venv and activate.sh are not touched; source and nuclear data are shared.
# A DAGMC smoke test (openmc-dagmc-smoke.py: eigenvalue and 14.1 MeV fixed source through OpenMC's DAGMC test model) runs
# after the build.
#
# usage: OPENMC_BASE_PYTHON=<python >= 3.11> [OPENMC_HDF5_ROOT=<SERIAL hdf5 prefix with include/hdf5.h>] \
#        [OPENMC_USE_DAGMC=1 [OPENMC_DAGMC_LOCKFILE=<dagmc-conda-explicit.txt of an earlier build>]] [LUX_BUILD_ROOT=<dir, default <repo>/.hpc-build/lux>] \
#        [LUX_CONDA=<conda or mamba executable>] \
#        [OPENMC_CXX=<g++>] [OPENMC_CC=<gcc>] [OPENMC_DATA_DIR=<existing nuclear data>] \
#        bash deployments/lux/setup/build-openmc-lux.sh
# The g++ must be new enough for OpenMC; the default is the Lux GCC 14.4.0 toolchain when present.
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(CDPATH= cd -P -- "${SCRIPT_DIR}/../../.." && pwd -P)"
BUILD_ROOT="${LUX_BUILD_ROOT:-${REPO}/.hpc-build/lux}"
ROOT="${BUILD_ROOT}/openmc"
LUX_GCC_BIN="${LUX_GCC_BIN:-/sw/lux/gcc/14.4.0/bin}"
USE_DAGMC="${OPENMC_USE_DAGMC:-0}"
DAGMC_PREFIX="${BUILD_ROOT}/dagmc"
# conda-forge packages of the DAGMC build; eigen is needed by the CMake config DAGMC installs.
DAGMC_PACKAGES=("dagmc=3.2.4=nompi*" "moab=5.7.*=nompi*" "hdf5=1.14.*=nompi*" "eigen")

find_conda() {
    CONDA_BIN="${LUX_CONDA:-}"
    [[ -n "${CONDA_BIN}" ]] || CONDA_BIN="$(ls -d /sw/lux/miniforge3/*/bin/conda 2>/dev/null | tail -n 1 || true)"
    # A bare name such as "mamba" is resolved through PATH before the executable test.
    [[ "${CONDA_BIN}" == */* ]] || CONDA_BIN="$(command -v "${CONDA_BIN}" 2>/dev/null || true)"
    [[ -n "${CONDA_BIN}" && -x "${CONDA_BIN}" ]] || {
        echo "$1 and no conda found: set OPENMC_HDF5_ROOT (serial, with include/hdf5.h) or LUX_CONDA" >&2
        exit 2
    }
}

if [[ "${USE_DAGMC}" == "1" ]]; then
    if [[ -n "${OPENMC_HDF5_ROOT:-}" && "${OPENMC_HDF5_ROOT}" != "${DAGMC_PREFIX}" ]]; then
        echo "OPENMC_USE_DAGMC=1 builds against the HDF5 in ${DAGMC_PREFIX} (shared with MOAB/DAGMC); unset OPENMC_HDF5_ROOT" >&2
        exit 2
    fi
    OPENMC_HDF5_ROOT="${DAGMC_PREFIX}"
    if [[ ! -d "${DAGMC_PREFIX}/lib/cmake/dagmc" || ! -d "${DAGMC_PREFIX}/include/eigen3" ]]; then
        find_conda "DAGMC requested"
        if [[ -n "${OPENMC_DAGMC_LOCKFILE:-}" ]]; then
            # Exact rebuild of a previous prefix from its explicit lockfile (dagmc-conda-explicit.txt).
            [[ -f "${OPENMC_DAGMC_LOCKFILE}" ]] || { echo "OPENMC_DAGMC_LOCKFILE not found: ${OPENMC_DAGMC_LOCKFILE}" >&2; exit 2; }
            echo "creating ${DAGMC_PREFIX} from ${OPENMC_DAGMC_LOCKFILE}"
            "${CONDA_BIN}" create -y -q -p "${DAGMC_PREFIX}" --file "${OPENMC_DAGMC_LOCKFILE}"
        elif [[ -d "${DAGMC_PREFIX}/conda-meta" ]]; then
            echo "installing ${DAGMC_PACKAGES[*]} (conda-forge) into ${DAGMC_PREFIX}"
            "${CONDA_BIN}" install -y -q -p "${DAGMC_PREFIX}" -c conda-forge --override-channels "${DAGMC_PACKAGES[@]}"
        else
            echo "installing ${DAGMC_PACKAGES[*]} (conda-forge) into ${DAGMC_PREFIX}"
            "${CONDA_BIN}" create -y -q -p "${DAGMC_PREFIX}" -c conda-forge --override-channels "${DAGMC_PACKAGES[@]}"
        fi
    fi
    export OPENMC_DAGMC_ROOT="${DAGMC_PREFIX}"
elif [[ -z "${OPENMC_HDF5_ROOT:-}" ]]; then
    OPENMC_HDF5_ROOT="${BUILD_ROOT}/hdf5-serial"
    if [[ ! -f "${OPENMC_HDF5_ROOT}/include/hdf5.h" ]]; then
        find_conda "no serial HDF5 given"
        echo "installing serial HDF5 1.14 (conda-forge) into ${OPENMC_HDF5_ROOT}"
        "${CONDA_BIN}" create -y -q -p "${OPENMC_HDF5_ROOT}" -c conda-forge --override-channels "hdf5=1.14.*=nompi*"
    fi
fi
[[ -f "${OPENMC_HDF5_ROOT}/include/hdf5.h" ]] || { echo "no hdf5.h under ${OPENMC_HDF5_ROOT}" >&2; exit 2; }
[[ -r "${OPENMC_HDF5_ROOT}/include/H5pubconf.h" ]] || {
    echo "cannot read ${OPENMC_HDF5_ROOT}/include/H5pubconf.h, so the HDF5 build mode cannot be verified as serial" >&2
    exit 2
}
if grep -qE '^[[:space:]]*#[[:space:]]*define[[:space:]]+H5_HAVE_PARALLEL[[:space:]]+1' "${OPENMC_HDF5_ROOT}/include/H5pubconf.h"; then
    echo "OPENMC_HDF5_ROOT=${OPENMC_HDF5_ROOT} is a PARALLEL (MPI) HDF5; this serial OpenMC build needs a serial one" >&2
    echo "(the Lux hdf5 module is parallel). Unset OPENMC_HDF5_ROOT to install a serial HDF5 automatically." >&2
    exit 2
fi
BASE_PY="${OPENMC_BASE_PYTHON:?set OPENMC_BASE_PYTHON to a Python >= 3.11}"
if [[ -x "${LUX_GCC_BIN}/g++" ]]; then
    export OPENMC_CXX="${OPENMC_CXX:-${LUX_GCC_BIN}/g++}" OPENMC_CC="${OPENMC_CC:-${LUX_GCC_BIN}/gcc}"
    export LD_LIBRARY_PATH="${LUX_GCC_BIN}/../lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
else
    export OPENMC_CXX="${OPENMC_CXX:-g++}" OPENMC_CC="${OPENMC_CC:-gcc}"
fi
export OPENMC_HDF5_ROOT
export OPENMC_DIR="${OPENMC_DIR:-${ROOT}/src}"
export OPENMC_DATA_DIR="${OPENMC_DATA_DIR:-${ROOT}/data}"
export OPENMC_RUNTIME_LIBS="${OPENMC_RUNTIME_LIBS:-${OPENMC_HDF5_ROOT}/lib:${LUX_GCC_BIN}/../lib64}"
export XALT_EXECUTABLE_TRACKING=no
echo "g++: $("${OPENMC_CXX}" --version | head -n 1)"

# The DAGMC build gets its own venv (the Python package carries its own libopenmc.so), CMake build
# directory and record; the default build's are left alone.
ENV_ROOT="${ROOT}"
EXE_DIR="${OPENMC_DIR}/build/bin"
if [[ "${USE_DAGMC}" == "1" ]]; then
    ENV_ROOT="${BUILD_ROOT}/openmc-dagmc"
    EXE_DIR="${OPENMC_DIR}/build-dagmc/bin"
    export OPENMC_BUILD_DIR="${OPENMC_DIR}/build-dagmc" OPENMC_RECORD="${ENV_ROOT}/openmc-build-record.txt"
fi
mkdir -p "${ROOT}" "${ENV_ROOT}"
[[ -x "${ENV_ROOT}/venv/bin/python" ]] || "${BASE_PY}" -m venv "${ENV_ROOT}/venv"
# shellcheck disable=SC1091
source "${ENV_ROOT}/venv/bin/activate"

bash "${SCRIPT_DIR}/../../common/setup/build-openmc.sh"

cat > "${ENV_ROOT}/activate.sh" <<EOT
# Generated by build-openmc-lux.sh; source before running OpenMC on Lux.
source "${ENV_ROOT}/venv/bin/activate"
export OPENMC_CROSS_SECTIONS="${OPENMC_DATA_DIR}/endfb-viii.0-hdf5/cross_sections.xml"
export OPENMC_CHAIN_FILE="${OPENMC_DATA_DIR}/chain_endfb80_pwr.xml"
export LD_LIBRARY_PATH="${OPENMC_RUNTIME_LIBS}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
export XALT_EXECUTABLE_TRACKING=no
EOT
if [[ "${USE_DAGMC}" == "1" ]]; then
    cat >> "${ENV_ROOT}/activate.sh" <<EOT
export OPENMC_EXECUTABLE="${EXE_DIR}/openmc"
export PATH="${EXE_DIR}\${PATH:+:\${PATH}}"
EOT
    # Versions of the conda-forge libraries the DAGMC build links against.
    [[ -n "${CONDA_BIN:-}" ]] || find_conda "cannot list the DAGMC prefix"
    "${CONDA_BIN}" list -p "${DAGMC_PREFIX}" \
        '^(dagmc|moab|hdf5|eigen|double-down|embree)$' | awk '!/^#/ {print $1 "=" $2 " (" $3 ")"}' | tee -a "${OPENMC_RECORD}"
    # Exact package URLs and checksums of the whole prefix: feed this file back as OPENMC_DAGMC_LOCKFILE
    # to recreate the same libraries (the conda-forge solve itself moves over time).
    "${CONDA_BIN}" list -p "${DAGMC_PREFIX}" --explicit --md5 > "${ENV_ROOT}/dagmc-conda-explicit.txt"
    echo "dagmc_lockfile=${ENV_ROOT}/dagmc-conda-explicit.txt sha256=$(sha256sum "${ENV_ROOT}/dagmc-conda-explicit.txt" | cut -d' ' -f1)" \
        | tee -a "${OPENMC_RECORD}"
    H5M="${OPENMC_DIR}/tests/regression_tests/dagmc/legacy/dagmc.h5m"
    if [[ "${OPENMC_SKIP_SMOKE:-0}" == "1" ]]; then
        echo "dagmc_smoke=skipped (OPENMC_SKIP_SMOKE=1)" | tee -a "${OPENMC_RECORD}"
    elif [[ ! -f "${H5M}" ]]; then
        echo "WARNING: ${H5M} not found, so the DAGMC smoke test did NOT run" >&2
        echo "dagmc_smoke=not-run (no test model)" | tee -a "${OPENMC_RECORD}"
    else
        (
            # shellcheck disable=SC1091
            source "${ENV_ROOT}/activate.sh"
            python "${SCRIPT_DIR}/../../common/setup/openmc-dagmc-smoke.py" "${H5M}"
        ) 2>&1 | tee "${ENV_ROOT}/dagmc-smoke.log"
        # set -o pipefail makes a failing smoke test stop the script before this line.
        echo "dagmc_smoke=PASS log=${ENV_ROOT}/dagmc-smoke.log" | tee -a "${OPENMC_RECORD}"
    fi
fi
echo "Environment for jobs: source ${ENV_ROOT}/activate.sh"
