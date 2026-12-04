#!/usr/bin/env bash
# Self-contained matsim-agents + HydraGNN environment for OLCF Lux (MI355X, gfx950, ROCm 7.14).
#
# Everything needed to build the Python environment lives in this file; it does not use any
# HydraGNN installer script. The only external source pins are:
#   * HydraGNN model source: the frozen commit required by docs/hydragnn-frozen-source.md
#   * ROCm PyG forks / third-party builds listed under "Compiled dependencies" below
# HydraGNN only: no MACE and no UMA environments.
# Run on a LOGIN node (compute nodes have no outbound network: conda, pip and git clone need it).
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATSIM_DIR="${MATSIM_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
# Do not change the model-source pin without the approval docs/hydragnn-frozen-source.md describes.
HYDRAGNN_REPO="${HYDRAGNN_REPO:-https://github.com/allaffa/HydraGNN.git}"
HYDRAGNN_REF="${HYDRAGNN_REF:-81d5b88304f20bb45c840571e2e26c490d1b19da}"
HYDRAGNN_DIR="${HYDRAGNN_DIR:-$(dirname "${MATSIM_DIR}")/HydraGNN-e4b-frozen-81d5b883}"
INSTALL_ROOT="${INSTALL_ROOT:-${MATSIM_DIR}/.hpc-build/lux}"
VENV_PATH="${VENV_PATH:-${MATSIM_DIR}/.venv}"
MATSIM_EXTRAS="${MATSIM_EXTRAS:-hydragnn,dev,openai,ollama,anthropic,huggingface}"
PYTHON_VERSION="${PYTHON_VERSION:-3.13}"
RECREATE_ENV="${RECREATE_ENV:-0}"
INSTALL_UMA="${INSTALL_UMA:-0}"
INSTALL_MACE="${INSTALL_MACE:-0}"

# Package pins (kept in step with pyproject.toml).
ROCM_MM="7.14"
TORCH_VERSION="${TORCH_VERSION:-2.15.0}"
PYTORCH_ROCM_INDEX_URL="https://download.pytorch.org/whl/rocm${ROCM_MM}"
NUMPY_VERSION="${NUMPY_VERSION:-2.4.6}"
SCIPY_VERSION="${SCIPY_VERSION:-1.17.1}"
ASE_VERSION="${ASE_VERSION:-3.29.0}"
E3NN_VERSION="${E3NN_VERSION:-0.5.1}"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx950}"

log() { printf '\033[1;34m[lux-install]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[lux-install]\033[0m %s\n' "$*" >&2; exit 1; }

[[ -f "${MATSIM_DIR}/pyproject.toml" ]] || die "matsim-agents checkout not found: ${MATSIM_DIR}"
command -v git >/dev/null || die "git is required"
[[ "${INSTALL_UMA}" == "1" || "${INSTALL_MACE}" == "1" ]] \
    && die "UMA/MACE environments are not wired for Lux; this environment is HydraGNN only"

# ---- frozen HydraGNN model source -------------------------------------------------------------
if [[ ! -d "${HYDRAGNN_DIR}/.git" ]]; then
    log "Cloning ${HYDRAGNN_REPO} into ${HYDRAGNN_DIR}"
    git clone --no-checkout "${HYDRAGNN_REPO}" "${HYDRAGNN_DIR}"
else
    git -C "${HYDRAGNN_DIR}" diff --quiet && git -C "${HYDRAGNN_DIR}" diff --cached --quiet \
        || die "checkout has local changes: ${HYDRAGNN_DIR}"
fi
git -C "${HYDRAGNN_DIR}" cat-file -e "${HYDRAGNN_REF}^{commit}" 2>/dev/null \
    || git -C "${HYDRAGNN_DIR}" fetch origin "${HYDRAGNN_REF}"
git -C "${HYDRAGNN_DIR}" checkout --detach "${HYDRAGNN_REF}"
[[ "$(git -C "${HYDRAGNN_DIR}" rev-parse HEAD)" == "${HYDRAGNN_REF}" ]] \
    || die "${HYDRAGNN_DIR} is not at ${HYDRAGNN_REF}; refusing to continue"
log "HydraGNN model source ${HYDRAGNN_REF}"

# ---- pinned head-surgery repo (utils/update_model.py) ------------------------------------------
FT_PIN="${MATSIM_DIR}/src/matsim_agents/backends/mlip/hydragnn_ft_pin.json"
HYDRAGNN_FT_REPO_URL="$(grep -o '"repository": *"[^"]*"' "${FT_PIN}" | sed 's/.*: *"//;s/"$//')"
HYDRAGNN_FT_REF="$(grep -o '"commit": *"[0-9a-f]\{40\}"' "${FT_PIN}" | grep -o '[0-9a-f]\{40\}')"
HYDRAGNN_FT_REPO="${HYDRAGNN_FT_REPO:-$(dirname "${MATSIM_DIR}")/HydraGNN_GFM_FineTuning4Materials}"
if [[ ! -d "${HYDRAGNN_FT_REPO}/.git" ]]; then
    git clone --no-checkout "${HYDRAGNN_FT_REPO_URL}" "${HYDRAGNN_FT_REPO}"
else
    git -C "${HYDRAGNN_FT_REPO}" diff --quiet && git -C "${HYDRAGNN_FT_REPO}" diff --cached --quiet \
        || die "checkout has local changes: ${HYDRAGNN_FT_REPO}"
fi
git -C "${HYDRAGNN_FT_REPO}" cat-file -e "${HYDRAGNN_FT_REF}^{commit}" 2>/dev/null \
    || git -C "${HYDRAGNN_FT_REPO}" fetch origin "${HYDRAGNN_FT_REF}"
git -C "${HYDRAGNN_FT_REPO}" checkout --detach "${HYDRAGNN_FT_REF}"
[[ "$(git -C "${HYDRAGNN_FT_REPO}" rev-parse HEAD)" == "${HYDRAGNN_FT_REF}" ]] \
    || die "${HYDRAGNN_FT_REPO} is not at ${HYDRAGNN_FT_REF}; refusing to continue"
log "Fine-tuning (head surgery) source ${HYDRAGNN_FT_REF}"

# ---- modules ----------------------------------------------------------------------------------
export LD_PRELOAD=""
# shellcheck disable=SC1091
source /sw/lux/init/profile
command -v module >/dev/null || die "'module' not found: run on Lux"
module reset
module load rocm/7.14.0 gcc/14.4.0 git-lfs/3.7.1 mpich/5.0.1 miniforge3/26.3.2-3
command -v conda >/dev/null || die "conda not found after loading miniforge3"
export LD_LIBRARY_PATH="${CRAY_LD_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"
MPICC="${MPICC:-mpicc}"; MPICXX="${MPICXX:-mpicxx}"; MPIF90="${MPIF90:-mpif90}"
for c in "${MPICC}" "${MPICXX}" "${MPIF90}" cmake wget; do command -v "$c" >/dev/null || die "missing tool: $c"; done
case "$(module -t list 2>&1)" in *rocm/7.14*) ;; *) die "rocm/7.14.0 module is not loaded" ;; esac

# ---- conda environment ------------------------------------------------------------------------
mkdir -p "${INSTALL_ROOT}"
if [[ -d "${VENV_PATH}" && "${RECREATE_ENV}" == "1" ]]; then
    log "Removing ${VENV_PATH}"
    conda env remove -p "${VENV_PATH}" -y || rm -rf "${VENV_PATH}"
fi
[[ -d "${VENV_PATH}" ]] || conda create -y -p "${VENV_PATH}" "python=${PYTHON_VERSION}"
# shellcheck disable=SC1091
source activate "${VENV_PATH}"
PYTHON="${VENV_PATH}/bin/python"
log "Python $("${PYTHON}" --version) at ${PYTHON}"

# Constraints keep every later install (including build-time resolution) on the pinned versions.
CONSTRAINTS="${INSTALL_ROOT}/constraints.txt"
printf 'numpy==%s\nscipy==%s\nase==%s\ne3nn==%s\n' \
    "${NUMPY_VERSION}" "${SCIPY_VERSION}" "${ASE_VERSION}" "${E3NN_VERSION}" > "${CONSTRAINTS}"
export PIP_CONSTRAINT="${CONSTRAINTS}"

pip_retry() {
    local tries=3 delay=3 i
    for ((i = 1; i <= tries; i++)); do
        "${PYTHON}" -m pip install --upgrade-strategy only-if-needed "$@" && return 0
        log "pip install failed (attempt ${i}/${tries}); retrying in ${delay}s"
        sleep "${delay}"; delay=$((delay * 2))
    done
    return 1
}
assert_pins() {
    "${PYTHON}" - <<PYEOF
import numpy
assert numpy.__version__ == "${NUMPY_VERSION}", f"numpy is {numpy.__version__}, expected ${NUMPY_VERSION}"
PYEOF
}

# ---- core Python packages ---------------------------------------------------------------------
log "Core Python packages"
pip_retry --disable-pip-version-check -U pip setuptools wheel
pip_retry "numpy==${NUMPY_VERSION}"
assert_pins
pip_retry ninja astunparse expecttest hypothesis psutil==7.1.0 pyyaml requests typing-extensions \
    filelock networkx jinja2 tqdm==4.67.1 pyparsing build Cython tensorboard==2.20.0 scikit-learn \
    pytest "scipy==${SCIPY_VERSION}" "ase==${ASE_VERSION}" rdkit jarvis-tools pymatgen igraph \
    mendeleev==0.20.0 lmdb h5py==3.14.0 vesin==0.4.2
# TensorFlow is intentionally not installed: TF and ROCm PyTorch each link their own LLVM and
# loading both aborts ("inconsistency in registered CommandLine options").

# ---- ROCm PyTorch -----------------------------------------------------------------------------
log "PyTorch ${TORCH_VERSION}+rocm${ROCM_MM} from ${PYTORCH_ROCM_INDEX_URL}"
pip_retry --index-url "${PYTORCH_ROCM_INDEX_URL}" "torch==${TORCH_VERSION}" torchvision
assert_pins
case "$("${PYTHON}" -c 'import torch; print(torch.__version__)')" in
    "${TORCH_VERSION}"+rocm*) ;;
    *) die "torch is not ${TORCH_VERSION}+rocm*" ;;
esac

# ---- Compiled dependencies --------------------------------------------------------------------
clone_at() {  # <dir> <repo> <ref> [extra git clone args]
    local dir="$1" repo="$2" ref="$3"; shift 3
    [[ -d "${dir}/.git" ]] || git clone "$@" "${repo}" "${dir}"
    git -C "${dir}" fetch --all --tags --quiet
    git -C "${dir}" checkout --quiet "${ref}"
    git -C "${dir}" submodule update --init --recursive
}
setup_install() {  # <dir>: legacy setup.py build+install with the plain GCC toolchain
    ( cd "$1" && rm -rf build && CC=gcc CXX=g++ "${PYTHON}" setup.py build && CC=gcc CXX=g++ "${PYTHON}" setup.py install )
    assert_pins
}

PYG="${INSTALL_ROOT}/PyTorch-Geometric-${ROCM_MM}"
mkdir -p "${PYG}"
log "torch_geometric"
clone_at "${PYG}/pytorch_geometric" https://github.com/pyg-team/pytorch_geometric.git 2.8.0
( cd "${PYG}/pytorch_geometric" && rm -rf build )
pip_retry "${PYG}/pytorch_geometric"
assert_pins
log "torch_scatter / torch_sparse (ROCm forks), torch_cluster / torch_spline_conv"
clone_at "${PYG}/pytorch_scatter" https://github.com/Looong01/pytorch_scatter-rocm.git 9799c51
setup_install "${PYG}/pytorch_scatter"
clone_at "${PYG}/pytorch_sparse" https://github.com/Looong01/pytorch_sparse-rocm.git 2340737
setup_install "${PYG}/pytorch_sparse"
clone_at "${PYG}/pytorch_cluster" https://github.com/rusty1s/pytorch_cluster.git 1.6.3-11-g4126a52
setup_install "${PYG}/pytorch_cluster"
clone_at "${PYG}/pytorch_spline_conv" https://github.com/rusty1s/pytorch_spline_conv.git 1.2.2-9-ga6d1020
setup_install "${PYG}/pytorch_spline_conv"

log "e3nn ${E3NN_VERSION}, torch-ema, torchmetrics"
pip_retry "e3nn==${E3NN_VERSION}" torch-ema==0.3 torchmetrics==1.4.0 torch-geometric==2.8.0
assert_pins

log "mpi4py 4.1.1"
clone_at "${INSTALL_ROOT}/MPI4PY-Lux/mpi4py" https://github.com/mpi4py/mpi4py.git 4.1.1
( cd "${INSTALL_ROOT}/MPI4PY-Lux/mpi4py" && rm -rf build && CC="${MPICC}" CXX="${MPICXX}" pip_retry . )

log "ADIOS2 v2.10.2"
ADIOS2_ROOT="${INSTALL_ROOT}/ADIOS2-Lux"
clone_at "${ADIOS2_ROOT}/ADIOS2" https://github.com/ornladios/ADIOS2.git v2.10.2
CC="${MPICC}" CXX="${MPICXX}" FC="${MPIF90}" cmake \
    -DCMAKE_INSTALL_PREFIX="${VENV_PATH}" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DADIOS2_USE_MPI=ON -DADIOS2_USE_Fortran=OFF -DADIOS2_BUILD_EXAMPLES_EXPERIMENTAL=OFF \
    -DADIOS2_BUILD_TESTING=OFF -DADIOS2_USE_HDF5=OFF -DADIOS2_USE_SST=OFF -DADIOS2_USE_BZip2=OFF \
    -DADIOS2_USE_PNG=OFF -DADIOS2_USE_DataSpaces=OFF -DADIOS2_USE_Python=ON \
    -DPython_EXECUTABLE="${PYTHON}" -B "${ADIOS2_ROOT}/build" -S "${ADIOS2_ROOT}/ADIOS2"
cmake --build "${ADIOS2_ROOT}/build" -j"${BUILD_JOBS:-16}"
cmake --install "${ADIOS2_ROOT}/build"

log "DDStore"
clone_at "${INSTALL_ROOT}/DDStore-Lux/DDStore" https://github.com/ORNL/DDStore.git origin/HEAD
( cd "${INSTALL_ROOT}/DDStore-Lux/DDStore" && CC="${MPICC}" CXX="${MPICXX}" pip_retry --no-build-isolation . )

log "DeepHyper"
clone_at "${INSTALL_ROOT}/DeepHyperLux/deephyper" https://github.com/deephyper/deephyper.git origin/HEAD
pip_retry "${INSTALL_ROOT}/DeepHyperLux/deephyper"
assert_pins

log "GPTL 8.1.1 + gptl4py"
GPTL_ROOT="${INSTALL_ROOT}/GPTLLux"
mkdir -p "${GPTL_ROOT}"
if [[ ! -d "${GPTL_ROOT}/gptl-8.1.1" ]]; then
    wget -q -O "${GPTL_ROOT}/gptl-8.1.1.tar.gz" https://github.com/jmrosinski/GPTL/releases/download/v8.1.1/gptl-8.1.1.tar.gz
    tar -C "${GPTL_ROOT}" -xf "${GPTL_ROOT}/gptl-8.1.1.tar.gz"
fi
( cd "${GPTL_ROOT}/gptl-8.1.1" && ./configure --prefix="${VENV_PATH}" --disable-libunwind \
    CC="${MPICC}" CXX="${MPICXX}" FC="${MPIF90}" && make install )
clone_at "${GPTL_ROOT}/gptl4py" https://github.com/jychoi-hpc/gptl4py.git origin/HEAD
( cd "${GPTL_ROOT}/gptl4py" && GPTL_DIR="${VENV_PATH}" CC="${MPICC}" CXX="${MPICXX}" pip_retry --no-build-isolation . )

# ---- HydraGNN (frozen) and matsim-agents ------------------------------------------------------
log "Installing frozen HydraGNN and matsim-agents"
"${PYTHON}" -m pip install --no-build-isolation --upgrade-strategy only-if-needed --no-deps "${HYDRAGNN_DIR}"
"${PYTHON}" -m pip install --upgrade-strategy only-if-needed "hatchling>=1.21"
"${PYTHON}" -m pip install --no-build-isolation --upgrade-strategy only-if-needed "${MATSIM_DIR}[${MATSIM_EXTRAS}]"
"${PYTHON}" -m pip install --upgrade-strategy only-if-needed hf_transfer
# Installing HydraGNN puts a top-level `tests` package into site-packages; it shadows matsim-agents'
# own tests (a regular package beats a namespace one), so remove it.
SITE_PACKAGES="$("${PYTHON}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
rm -rf "${SITE_PACKAGES}/tests"
# pymatgen and pymatgen-core overlap; uninstalling one can delete files of the other
# (pymatgen/core/__init__.py), so reinstall the core package last.
"${PYTHON}" -m pip install --force-reinstall --no-deps pymatgen-core
"${PYTHON}" -c "from pymatgen.core import Element"
# The frozen HydraGNN's own metadata pins an older stack (numpy 1.26.4, torch 2.8.0, scipy 1.14.1,
# torch_geometric 2.6.1, ...), so a strict `pip check` always reports it. Those pins are overridden on
# purpose (see the package pins above); the checks below verify what matters.
"${PYTHON}" -m pip check || log "pip check reports the frozen HydraGNN's old pins (expected); verifying selected packages instead"
"${PYTHON}" "${MATSIM_DIR}/deployments/common/setup/check-runtime-dependencies.py" \
    "matsim-agents[${MATSIM_EXTRAS}]"
# The pip-installed hydragnn lacks subpackages without __init__.py (e.g. hydragnn.utils); jobs use the
# pinned checkout on PYTHONPATH (deployments/common/hydragnn-env.sh), so verify the import that way.
PYTHONPATH="${HYDRAGNN_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON}" - <<PYEOF
import hydragnn, matsim_agents, torch
assert hydragnn.__file__.startswith("${HYDRAGNN_DIR}/"), hydragnn.__file__
print("verified", torch.__version__, hydragnn.__file__)
PYEOF
"${PYTHON}" - <<PYEOF
import ase, e3nn, numpy, scipy
want = {"numpy": (numpy, "${NUMPY_VERSION}"), "e3nn": (e3nn, "${E3NN_VERSION}"),
        "scipy": (scipy, "${SCIPY_VERSION}"), "ase": (ase, "${ASE_VERSION}")}
bad = {n: m.__version__ for n, (m, v) in want.items() if m.__version__ != v}
assert not bad, f"version mismatch: {bad}"
PYEOF

log "Complete. Activate with: source activate ${VENV_PATH}  (after `module load miniforge3/26.3.2-3`; set MATSIM_PY=${VENV_PATH}/bin/python for campaigns)"
log "HydraGNN source: ${HYDRAGNN_DIR} @ $(git -C "${HYDRAGNN_DIR}" rev-parse HEAD); export HYDRAGNN_ROOT=${HYDRAGNN_DIR} HYDRAGNN_FT_REPO=${HYDRAGNN_FT_REPO} for job scripts (or source deployments/common/hydragnn-env.sh)"
log "Then verify backends with: matsim-agents capabilities check"
