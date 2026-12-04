#!/usr/bin/env bash
# Lays out the Lux QE validation harness (harness/, smoke-test/, pseudopotentials) under a root
# directory, in the layout the scripts were run in, and rewrites their absolute paths to it.
#
# usage: QE_SRC=<qe source tree> [QE_GPU_BIN=<dir>] [QE_CPU_BIN=<dir>] [QE_MODULEFILES=<dir>] [SLURM_ACCOUNT=<acct>] \
#        bash deployments/lux/validation/install.sh <root>
#
#   QE_SRC         QE source tree the recipe built (its test-suite/, pseudo/ and NEB/examples/
#                  are used). Linked as <root>/src unless <root>/src already exists.
#   QE_GPU_BIN     bin/ of the GPU install (build-qe-gpu-lux.sh), linked as
#                  <root>/release/develop_omp5-gpu-47ac73d3/bin, the path the scripts call.
#   QE_CPU_BIN     same for the CPU install (QE_FLAVOR=cpu), as release/develop_omp5-cpu-47ac73d3/bin.
#   QE_MODULEFILES modulefiles directory of the recipe (default <QE_PREFIX>/modulefiles), linked as
#                  <root>/modulefiles for module-check.sh.
#   SLURM_ACCOUNT  replaces the account in the #SBATCH lines (default: lrn130).
#
# Needs network access (curl) for the pseudopotentials: run it on a login node.
set -euo pipefail

[ $# -eq 1 ] || { sed -n '2,17p' "$0"; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"
mkdir -p "$1"
ROOT="$(cd "$1" && pwd)"
QE_SRC="${QE_SRC:-${ROOT}/src}"
ACCOUNT="${SLURM_ACCOUNT:-lrn130}"
SITE=https://pseudopotentials.quantum-espresso.org/upf_files

[ -d "${QE_SRC}/test-suite" ] || { echo "QE_SRC=${QE_SRC} has no test-suite/" >&2; exit 1; }
[ -e "${ROOT}/src" ] || ln -s "${QE_SRC}" "${ROOT}/src"

FT="${ROOT}/feature-tests"
mkdir -p "${FT}/pseudo" "${ROOT}/smoke-test" "${ROOT}/pslibrary"
cp -rp "${HERE}/harness/." "${FT}/"
cp -p "${HERE}/smoke-test/"* "${ROOT}/smoke-test/"

# The scripts as run on Lux, with their absolute paths moved to ROOT (longest prefix first).
OLD=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
for f in "${FT}"/*.sh "${FT}"/*.py; do
    sed -i -e "s|${OLD}/matsim-agents/external/quantum-espresso/lux|${ROOT}|g" \
           -e "s|${OLD}/matsim-agents|${REPO}|g" \
           -e "s|${OLD}/pslibrary-1.0.0-pbe-paw|${ROOT}/pslibrary|g" \
           -e "s|^#SBATCH --account=lrn130|#SBATCH --account=${ACCOUNT}|" "${f}"
done

for flavor in gpu cpu; do
    var="QE_${flavor^^}_BIN"
    if [ -n "${!var:-}" ]; then
        mkdir -p "${ROOT}/release/develop_omp5-${flavor}-47ac73d3"
        ln -sfn "${!var}" "${ROOT}/release/develop_omp5-${flavor}-47ac73d3/bin"
    fi
done

if [ -n "${QE_MODULEFILES:-}" ] && [ ! -e "${ROOT}/modulefiles" ]; then ln -s "${QE_MODULEFILES}" "${ROOT}/modulefiles"; fi

# Pseudopotentials: QE's own pseudo/ directory, the QE pseudopotential site, or (the
# W-alloy benchmark's) pslibrary 1.0.0, all checked against the SHA-256 the runs used.
bad=0
while read -r sum name src; do
    case "${src}" in
        pslibrary) dest="${ROOT}/pslibrary/${name}" ;;
        *)         dest="${FT}/pseudo/${name}" ;;
    esac
    if ! { [ -f "${dest}" ] && echo "${sum}  ${dest}" | sha256sum -c --quiet - 2>/dev/null; }; then
        if [ "${src}" = qe-src ] && [ -f "${QE_SRC}/pseudo/${name}" ]; then
            cp "${QE_SRC}/pseudo/${name}" "${dest}"
        else
            curl -sSfL -o "${dest}" "${SITE}/${name}" || true
        fi
    fi
    echo "${sum}  ${dest}" | sha256sum -c --quiet - || { echo "checksum mismatch: ${name}" >&2; bad=$((bad+1)); }
done < "${HERE}/pseudo-manifest.txt"
[ "${bad}" -eq 0 ] || { echo "${bad} pseudopotentials missing or different" >&2; exit 1; }

echo "harness in ${FT}"
for flavor in gpu cpu; do
    b="${ROOT}/release/develop_omp5-${flavor}-47ac73d3/bin"
    [ -e "${b}/pw.x" ] || echo "note: ${b}/pw.x does not exist yet (set QE_${flavor^^}_BIN)"
done
