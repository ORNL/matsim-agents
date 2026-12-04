#!/usr/bin/env bash
# Build Quantum ESPRESSO with AMD MI355X (gfx950) OpenMP target offload on Lux:
# pw.x, neb.x, ph.x, hp.x, pp.x, dos.x, projwfc.x, and bands.x.
#
# Uses QE's develop_omp5 branch, which carries the OpenMP GPU implementation of PW,
# plus a patch for the Lux AMD LLVM/ROCm toolchain. Lux compute nodes have no network
# access, so fetch the sources on a login node first:
#
#   PREPARE_ONLY=1 bash deployments/lux/setup/build-qe-gpu-lux.sh   # login node
#   bash deployments/lux/setup/build-qe-gpu-lux.sh                  # login or compute node
#
# Output: external/quantum-espresso/lux/install-gpu/bin, qe-build-record.txt, and the
# modulefile modulefiles/quantum-espresso/develop_omp5-gpu.lua.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

if [[ ! -f "${REPO}/pyproject.toml" ]]; then
    echo "ERROR: Could not detect the matsim-agents root at ${REPO}" >&2
    exit 1
fi

QE_VERSION="${QE_VERSION:-develop_omp5}"
QE_REPO="${QE_REPO:-https://gitlab.com/QEF/q-e.git}"
# Revision validated on Lux; the toolchain patch is based on this layout.
QE_COMMIT="${QE_COMMIT:-50d1c488aa070cfcf3a3b27b74853626837c0adf}"
QE_PATCH="${QE_PATCH:-${SCRIPT_DIR}/patches/qe-develop-omp5-lux-amdflang.patch}"
WANNIER90_PATCH="${WANNIER90_PATCH:-${SCRIPT_DIR}/patches/wannier90-lux-amdflang.patch}"
# GPU ports of the PW hot spots (Davidson g_psi, rocSOLVER diagonalization, init_us_2,
# usnldiag). Applied on top of the toolchain patch; inactive in the CPU build.
QE_GPU_PATCH="${QE_GPU_PATCH:-${SCRIPT_DIR}/patches/qe-lux-gpu-port.patch}"
QE_SUBMODULES="external/devxlib external/mbd external/wannier90"
# gpu: OpenMP target offload. cpu: the same patched source without offload, for tools that
# have no GPU code and as a numerical reference (see build-qe-cpu-lux.sh).
QE_FLAVOR="${QE_FLAVOR:-gpu}"
QE_PREFIX="${QE_PREFIX:-${REPO}/external/quantum-espresso/lux}"
SRC_DIR="${SRC_DIR:-${QE_PREFIX}/src}"
BUILD_DIR="${BUILD_DIR:-${QE_PREFIX}/build-${QE_FLAVOR}}"
INSTALL_DIR="${INSTALL_DIR:-${QE_PREFIX}/install-${QE_FLAVOR}}"
# "module use ${MODULEFILE_DIR}" makes the build loadable as quantum-espresso/<branch>-<flavor>.
MODULEFILE_DIR="${MODULEFILE_DIR:-${QE_PREFIX}/modulefiles}"
PREPARE_ONLY="${PREPARE_ONLY:-0}"
CLEAN_BUILD="${CLEAN_BUILD:-1}"
NCORES="${NCORES:-${SLURM_CPUS_ON_NODE:-8}}"
ROCM_MODULE="${ROCM_MODULE:-rocm/7.2.4}"
AMD_LLVM_MODULE="${AMD_LLVM_MODULE:-amd-llvm/7.2.4}"
MPI_MODULE="${MPI_MODULE:-openmpi/5.0.10}"
FFTW_MODULE="${FFTW_MODULE:-amdfftw/5.3}"
AMDBLIS_MODULE="${AMDBLIS_MODULE:-amdblis/5.3}"
AMDLIBFLAME_MODULE="${AMDLIBFLAME_MODULE:-amdlibflame/5.3}"
# CPU build only: OpenMP threads and ScaLAPACK (AOCL, built for this MPI and compiler) for the
# subspace diagonalization. QE_CPU_OPENMP=0 QE_CPU_SCALAPACK=0 gives the MPI-only build that the
# 47ac73d3 CPU release was.
QE_CPU_OPENMP="${QE_CPU_OPENMP:-1}"
QE_CPU_SCALAPACK="${QE_CPU_SCALAPACK:-1}"
SCALAPACK_MODULE="${SCALAPACK_MODULE:-amdscalapack/5.3}"
CMAKE_MODULE="${CMAKE_MODULE:-}"
GIT_MODULE="${GIT_MODULE:-}"
AMDGPU_TARGET="${AMDGPU_TARGET:-gfx950}"
EXTRA_CMAKE_ARGS="${EXTRA_CMAKE_ARGS:-}"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

command -v module >/dev/null 2>&1 || die "Lmod's module command is unavailable"
[[ "${QE_FLAVOR}" == gpu || "${QE_FLAVOR}" == cpu ]] || die "QE_FLAVOR must be gpu or cpu, not ${QE_FLAVOR}"
module reset
module load "${ROCM_MODULE}"
module load "${AMD_LLVM_MODULE}"
module load "${MPI_MODULE}"
module load "${FFTW_MODULE}"
module load "${AMDBLIS_MODULE}"
module load "${AMDLIBFLAME_MODULE}"
TOOLCHAIN_MODULES=("${ROCM_MODULE}" "${AMD_LLVM_MODULE}" "${MPI_MODULE}" "${FFTW_MODULE}"
                   "${AMDBLIS_MODULE}" "${AMDLIBFLAME_MODULE}")
if [[ "${QE_FLAVOR}" == cpu && "${QE_CPU_SCALAPACK}" == 1 ]]; then
    module load "${SCALAPACK_MODULE}"
    TOOLCHAIN_MODULES+=("${SCALAPACK_MODULE}")
fi
[[ -z "${CMAKE_MODULE}" ]] || module load "${CMAKE_MODULE}"
[[ -z "${GIT_MODULE}" ]] || module load "${GIT_MODULE}"

for tool in git cmake amdclang amdclang++ amdflang mpicc mpifort make; do
    command -v "${tool}" >/dev/null 2>&1 || die "Required tool not found: ${tool}"
done
[[ -f "${QE_PATCH}" ]] || die "QE patch not found: ${QE_PATCH}"
[[ -f "${WANNIER90_PATCH}" ]] || die "Wannier90 patch not found: ${WANNIER90_PATCH}"
[[ -f "${QE_GPU_PATCH}" ]] || die "QE GPU port patch not found: ${QE_GPU_PATCH}"
# git -C resolves a relative path from the source directory, not from here.
QE_PATCH="$(realpath "${QE_PATCH}")"
WANNIER90_PATCH="$(realpath "${WANNIER90_PATCH}")"
QE_GPU_PATCH="$(realpath "${QE_GPU_PATCH}")"

echo "Quantum ESPRESSO ${QE_FLAVOR} build on Lux"
echo "Host:        $(hostname)"
echo "QE branch:   ${QE_VERSION}"
echo "QE commit:   ${QE_COMMIT}"
echo "Source:      ${SRC_DIR}"
echo "Build dir:   ${BUILD_DIR}"
echo "Install:     ${INSTALL_DIR}"
echo "Target arch: ${AMDGPU_TARGET}"
echo "NCORES:      ${NCORES}"
module list 2>&1 || true

# --- Sources (the steps that need network access are skipped once complete) ---
if [[ ! -d "${SRC_DIR}/.git" && ! -f "${SRC_DIR}/.git" ]]; then
    mkdir -p "$(dirname "${SRC_DIR}")"
    git clone --branch "${QE_VERSION}" "${QE_REPO}" "${SRC_DIR}"
fi
if ! git -C "${SRC_DIR}" cat-file -e "${QE_COMMIT}^{commit}" 2>/dev/null; then
    git -C "${SRC_DIR}" fetch origin "${QE_VERSION}" \
        || die "QE_COMMIT is not in ${SRC_DIR} and could not be fetched (compute nodes have no network)"
fi
if [[ "$(git -C "${SRC_DIR}" rev-parse HEAD)" != "${QE_COMMIT}" ]]; then
    git -C "${SRC_DIR}" checkout --quiet --detach "${QE_COMMIT}" \
        || die "Cannot check out ${QE_COMMIT}; ${SRC_DIR} has conflicting local changes"
fi
for submodule in ${QE_SUBMODULES}; do
    # "git submodule status" prefixes a checkout that matches the recorded commit with a space.
    if [[ "$(git -C "${SRC_DIR}" submodule status "${submodule}")" != " "* ]]; then
        git -C "${SRC_DIR}" submodule update --init "${submodule}" \
            || die "Could not fetch ${submodule}; run with PREPARE_ONLY=1 on a login node first"
    fi
done

apply_patch() { # <git directory> <patch> <label>
    if git -C "$1" apply --reverse --check "$2" 2>/dev/null; then
        echo "$3 patch already applied"
    elif git -C "$1" apply --check "$2" 2>/dev/null; then
        echo "Applying $3 patch"
        git -C "$1" apply "$2"
    else
        die "$3 patch does not apply to this revision, or $1 holds an earlier version of it (reset that source tree): $2"
    fi
}
apply_patch "${SRC_DIR}" "${QE_PATCH}" "QE Lux toolchain"
apply_patch "${SRC_DIR}" "${QE_GPU_PATCH}" "QE Lux GPU port"
# Wannier90 is a submodule, so its fix (needed by epw.x) cannot be part of the QE patch.
apply_patch "${SRC_DIR}/external/wannier90" "${WANNIER90_PATCH}" "Wannier90 Lux toolchain"

if [[ "${PREPARE_ONLY}" == "1" ]]; then
    echo "Sources are ready in ${SRC_DIR}; rerun without PREPARE_ONLY to build."
    exit 0
fi

# --- Configure and build ---
if [[ "${CLEAN_BUILD}" == "1" ]]; then
    rm -rf "${BUILD_DIR}"
fi
mkdir -p "${BUILD_DIR}" "${INSTALL_DIR}/bin"

EXTRA_CMAKE_ARGS_ARRAY=()
if [[ -n "${EXTRA_CMAKE_ARGS}" ]]; then
    read -r -a EXTRA_CMAKE_ARGS_ARRAY <<< "${EXTRA_CMAKE_ARGS}"
fi

if [[ "${QE_FLAVOR}" == gpu ]]; then
    # -fno-version-loops-for-stride must follow -O3: Flang's loop versioning duplicates
    # target regions on the host only, leaving kernels that are missing from the device image.
    FLAVOR_CMAKE_ARGS=(
        -DCMAKE_HIP_ARCHITECTURES="${AMDGPU_TARGET}"
        -DQE_OFFLOAD_ARCH="${AMDGPU_TARGET}"
        -DCMAKE_Fortran_FLAGS_RELEASE="-O3 -fno-version-loops-for-stride"
        -DQE_ENABLE_OPENMP=ON
        -DQE_ENABLE_SCALAPACK=OFF
        -DQE_ENABLE_OFFLOAD=ON
        -DQE_ENABLE_ROCM=ON
    )
    # Only these executables are supported: the patch gives each a link line without repeated
    # static libraries, which otherwise duplicate device symbols with LLVM offload linking.
    QE_EXECUTABLES=(pw.x neb.x ph.x hp.x pp.x dos.x projwfc.x bands.x)
    QE_TARGETS=(qe_pw_exe qe_neb_exe qe_phonon_ph_exe qe_hp_exe
                qe_pp_exe qe_pp_dos_exe qe_pp_projwfc_exe qe_pp_bands_exe)
    BUILD_RECORD="${QE_PREFIX}/qe-build-record.txt"
else
    onoff() { [[ "$1" == 1 ]] && echo ON || echo OFF; }
    FLAVOR_CMAKE_ARGS=(
        -DQE_ENABLE_OPENMP="$(onoff "${QE_CPU_OPENMP}")"
        -DQE_ENABLE_SCALAPACK="$(onoff "${QE_CPU_SCALAPACK}")"
        -DQE_ENABLE_OFFLOAD=OFF
        -DQE_ENABLE_ROCM=OFF
    )
    QE_EXECUTABLES=(pw.x neb.x ph.x hp.x pp.x dos.x projwfc.x bands.x
                    q2r.x matdyn.x dynmat.x epw.x)
    QE_TARGETS=(qe_pw_exe qe_neb_exe qe_phonon_ph_exe qe_hp_exe
                qe_pp_exe qe_pp_dos_exe qe_pp_projwfc_exe qe_pp_bands_exe
                qe_phonon_q2r_exe qe_phonon_matdyn_exe qe_phonon_dynmat_exe qe_epw_exe)
    BUILD_RECORD="${QE_PREFIX}/qe-build-record-cpu.txt"
fi

cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_C_COMPILER=amdclang \
    -DCMAKE_CXX_COMPILER=amdclang++ \
    -DCMAKE_Fortran_COMPILER=amdflang \
    -DCMAKE_Fortran_FLAGS=-Wno-incompatible-implicit-interfaces \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,-z,execstack \
    -DMPI_C_COMPILER="$(command -v mpicc)" \
    -DMPI_Fortran_COMPILER="$(command -v mpifort)" \
    -DQE_ENABLE_MPI=ON \
    -DQE_ENABLE_HDF5=OFF \
    -DQE_ENABLE_LIBXC=OFF \
    -DQE_ENABLE_TEST=OFF \
    -DQE_FFTW_VENDOR=FFTW3 \
    -DBLA_VENDOR=AOCL \
    -DCMAKE_BUILD_TYPE=Release \
    "${FLAVOR_CMAKE_ARGS[@]}" \
    "${EXTRA_CMAKE_ARGS_ARRAY[@]}" 2>&1 | tee "${BUILD_DIR}/cmake.log"

cmake --build "${BUILD_DIR}" --parallel "${NCORES}" --target "${QE_TARGETS[@]}" \
    2>&1 | tee "${BUILD_DIR}/build.log"

for exe in "${QE_EXECUTABLES[@]}"; do
    [[ -x "${BUILD_DIR}/bin/${exe}" ]] || die "Build did not produce ${BUILD_DIR}/bin/${exe}"
    cp -f "${BUILD_DIR}/bin/${exe}" "${INSTALL_DIR}/bin/${exe}"
done

{
    printf 'Built: %s\n' "$(date -Is)"
    printf 'Host: %s\n' "$(hostname)"
    printf 'QE commit: %s\n' "$(git -C "${SRC_DIR}" rev-parse HEAD)"
    printf 'Flavor: %s\n' "${QE_FLAVOR}"
    printf 'Flavor CMake options: %s\n' "${FLAVOR_CMAKE_ARGS[*]}"
    [[ "${QE_FLAVOR}" != gpu ]] || printf 'Target: %s\n' "${AMDGPU_TARGET}"
    printf 'Applied patch SHA-256: %s\n' "$(sha256sum "${QE_PATCH}" | awk '{print $1}')"
    printf 'Applied GPU port patch SHA-256: %s\n' "$(sha256sum "${QE_GPU_PATCH}" | awk '{print $1}')"
    printf 'Applied Wannier90 patch SHA-256: %s\n' "$(sha256sum "${WANNIER90_PATCH}" | awk '{print $1}')"
    printf 'Modules:\n'
    module -t list 2>&1
    printf 'Executables (SHA-256):\n'
    (cd "${INSTALL_DIR}/bin" && sha256sum "${QE_EXECUTABLES[@]}")
} > "${BUILD_RECORD}"

# --- Modulefile (Lmod) for running this build without the launcher ---
MODULE_NAME="quantum-espresso/${QE_VERSION}-${QE_FLAVOR}"
MODULEFILE="${MODULEFILE_DIR}/${MODULE_NAME}.lua"
MODULE_SETTINGS=""
if [[ "${QE_FLAVOR}" == gpu ]]; then
    MODULE_SETTINGS='-- Settings the build was validated with.
setenv("OMP_NUM_THREADS", "1")
setenv("OMP_TARGET_OFFLOAD", "MANDATORY")'
elif [[ "${QE_CPU_OPENMP}" == 1 ]]; then
    MODULE_SETTINGS='-- One thread per MPI rank unless set otherwise after loading (BLIS is threaded too).
setenv("OMP_NUM_THREADS", "1")
-- QE asks for MPI_THREAD_MULTIPLE; with it, Open MPI 5.0.10 pml/ucx aborts in MPI_Finalize after
-- Fortran MPI_ISEND (ScaLAPACK runs). QE only calls MPI from one thread at a time (!$omp single).
setenv("OMPI_MPI_THREAD_LEVEL", "serialized")'
fi
mkdir -p "$(dirname "${MODULEFILE}")"
cat > "${MODULEFILE}" <<EOF
help([[
Quantum ESPRESSO ${QE_VERSION} (commit $(git -C "${SRC_DIR}" rev-parse --short=8 HEAD)) for Lux, ${QE_FLAVOR} build.
Executables: ${QE_EXECUTABLES[*]}
Guide: docs/quantum-espresso-lux.md in ORNL/matsim-agents.
]])
whatis("Name: quantum-espresso")
whatis("Version: ${QE_VERSION}-${QE_FLAVOR}")
whatis("Description: Quantum ESPRESSO ${QE_FLAVOR} build for Lux")

-- The toolchain the executables were built with, in load order.
$(printf 'depends_on("%s")\n' "${TOOLCHAIN_MODULES[@]}")

-- One QE flavor at a time: the GPU and CPU builds both provide pw.x.
family("quantum_espresso")

prepend_path("PATH", "$(realpath "${INSTALL_DIR}")/bin")
setenv("QE_ROOT", "$(realpath "${INSTALL_DIR}")")
${MODULE_SETTINGS}
EOF

echo "Build complete: ${QE_EXECUTABLES[*]} in ${INSTALL_DIR}/bin"
echo "To use it: module use $(realpath "${MODULEFILE_DIR}") && module load ${MODULE_NAME}"
