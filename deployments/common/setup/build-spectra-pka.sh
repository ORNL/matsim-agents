#!/bin/bash
# Build SPECTRA-PKA (serial Fortran, GPL-3.0) on a login node and run the upstream smoke test.
# Validated on Frontier only; on Perlmutter or Aurora load a GNU Fortran compiler first.
#
# Usage:   bash deployments/common/setup/build-spectra-pka.sh
# Env:     SPECTRA_PKA_DIR     checkout/build directory (default: <repo>/external/SPECTRA-PKA)
#          SPECTRA_PKA_COMMIT  upstream commit to build (default: the one validated on Frontier)
#          SPECTRA_PKA_FC      Fortran compiler (default: gfortran on PATH; validated with gfortran 7.5
#                              on Frontier and 14.4.0 on Lux, where it is not on PATH: see
#                              deployments/lux/setup/build-spectra-pka-lux.sh)
#          SPECTRA_PKA_SMOKE_DIR  scratch directory for the smoke test
#          SPECTRA_PKA_ALLOW_OTHER_COMMIT=1  build a checkout that is not at SPECTRA_PKA_COMMIT
# Needs internet for the clone, so run it on a login node. No scheduler allocation is required.

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(CDPATH= cd -P -- "${SCRIPT_DIR}/../../.." && pwd -P)"

UPSTREAM="https://github.com/fispact/SPECTRA-PKA.git"
COMMIT="${SPECTRA_PKA_COMMIT:-fff9e3f}"
SRC="${SPECTRA_PKA_DIR:-${REPO}/external/SPECTRA-PKA}"
FC="${SPECTRA_PKA_FC:-gfortran}"

FC_PATH="$(command -v "${FC}" || true)"
if [[ -z "${FC_PATH}" ]]; then
    echo "Fortran compiler not found: ${FC}" >&2
    echo "Put a gfortran on PATH or set SPECTRA_PKA_FC to its full path." >&2
    echo "On Lux the gcc module does not add it to PATH: use deployments/lux/setup/build-spectra-pka-lux.sh." >&2
    exit 2
fi
# A toolchain gfortran outside the system directories needs its own libgfortran at run time (smoke test).
FC_LIBDIR="$(CDPATH= cd -P -- "$(dirname "${FC_PATH}")/../lib64" 2>/dev/null && pwd -P || true)"
if [[ -n "${FC_LIBDIR}" && "${FC_LIBDIR}" != /usr/lib64 && "${FC_LIBDIR}" != /lib64 && -e "${FC_LIBDIR}/libgfortran.so" ]]; then
    export LD_LIBRARY_PATH="${FC_LIBDIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
command -v make >/dev/null || { echo "make not found" >&2; exit 2; }

if [[ ! -d "${SRC}/.git" ]]; then
    mkdir -p "$(dirname "${SRC}")"
    git clone "${UPSTREAM}" "${SRC}"
    git -C "${SRC}" checkout --quiet "${COMMIT}"
fi

HEAD_COMMIT="$(git -C "${SRC}" rev-parse HEAD)"
if [[ "${HEAD_COMMIT}" != "${COMMIT}"* && "${SPECTRA_PKA_ALLOW_OTHER_COMMIT:-0}" != "1" ]]; then
    echo "${SRC} is at ${HEAD_COMMIT}, expected ${COMMIT}." >&2
    echo "Check it out, or set SPECTRA_PKA_ALLOW_OTHER_COMMIT=1 to build it anyway." >&2
    exit 2
fi

echo "Compiler: $("${FC}" --version | head -1)"
echo "Source:   ${SRC} (${HEAD_COMMIT})"

# The Makefile has no module ordering, so a parallel build fails: never use make -j.
make -C "${SRC}" distclean
make -C "${SRC}" FF="${FC}" LD="${FC}"
EXE="${SRC}/spectra-pka"
[[ -x "${EXE}" ]] || { echo "build produced no executable" >&2; exit 1; }

# Smoke test on the bundled Zr data in a scratch copy; it checks the build, not any campaign.
WORK="${SPECTRA_PKA_SMOKE_DIR:-${REPO}/.hpc-build/spectra-pka-smoke}"
rm -rf "${WORK}"
mkdir -p "${WORK}"
TEST="${SRC}/manual/test"
REF="${TEST}/example_results"
cp -r "${TEST}/ZR.in" "${TEST}/fluxes_specter.dat" "${TEST}/example_data" "${WORK}/"
(cd "${WORK}" && timeout 300 "${EXE}" ZR.in > run.log 2>&1)

tail -1 "${WORK}/run.log" | grep -q "END as expected" || {
    echo "smoke test failed: missing 'END as expected' (see ${WORK}/run.log)" >&2
    exit 1
}
cmp -s "${WORK}/ZR.indexes" "${REF}/ZR.indexes" || {
    echo "smoke test failed: ZR.indexes differs from upstream" >&2
    exit 1
}
# The shipped ZR.out predates the current format (energy digits, dpa columns): informational.
if cmp -s "${WORK}/ZR.out" "${REF}/ZR.out"; then
    OUT_MATCH="byte-identical to upstream example_results"
else
    OUT_MATCH="differs from upstream example_results (older output format; see docs/external/spectra-pka.md)"
fi

{
    echo "commit=${HEAD_COMMIT}"
    echo "compiler=$("${FC}" --version | head -1)"
    echo "executable=${EXE}"
    echo "sha256=$(sha256sum "${EXE}" | cut -d' ' -f1)"
    echo "smoke_indexes=identical"
    echo "smoke_out=${OUT_MATCH}"
} > "${WORK}/build-record.txt"

cat "${WORK}/build-record.txt"
echo ""
echo "Use it with:  export SPECTRA_PKA_EXECUTABLE_PATH=${EXE}"
