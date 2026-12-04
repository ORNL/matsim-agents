#!/usr/bin/env bash
# One-shot, self-contained matsim-agents + HydraGNN environment for OLCF Lux.
# UMA and MACE environments are off by default on Lux (INSTALL_UMA=1 / INSTALL_MACE=1 to enable).
# Heavy: builds compiled PyG/MPI extensions; run on a compute node (salloc), not a login node.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATSIM_DIR="${MATSIM_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
# Model source: the frozen HydraGNN commit required by docs/hydragnn-frozen-source.md. Do not change it
# without the approval that document describes.
HYDRAGNN_REPO="${HYDRAGNN_REPO:-https://github.com/allaffa/HydraGNN.git}"
HYDRAGNN_REF="${HYDRAGNN_REF:-81d5b88304f20bb45c840571e2e26c490d1b19da}"
HYDRAGNN_DIR="${HYDRAGNN_DIR:-$(dirname "${MATSIM_DIR}")/HydraGNN-e4b-frozen-81d5b883}"
# Installer recipes only (the frozen commit has no scripts/hpc/): ORNL/HydraGNN main, pinned to a commit.
HYDRAGNN_INSTALLER_REPO="${HYDRAGNN_INSTALLER_REPO:-https://github.com/ORNL/HydraGNN.git}"
HYDRAGNN_INSTALLER_REF="${HYDRAGNN_INSTALLER_REF:-257e8dddb8e9d952164687ff5a123f9c77a91557}"
HYDRAGNN_INSTALLER_DIR="${HYDRAGNN_INSTALLER_DIR:-$(dirname "${MATSIM_DIR}")/HydraGNN-installer-${HYDRAGNN_INSTALLER_REF:0:8}}"
INSTALL_ROOT="${INSTALL_ROOT:-${MATSIM_DIR}/.hpc-build/lux}"
VENV_PATH="${VENV_PATH:-${MATSIM_DIR}/.venv}"
MATSIM_EXTRAS="${MATSIM_EXTRAS:-hydragnn,dev,openai,ollama,anthropic,huggingface}"
INSTALL_UMA="${INSTALL_UMA:-0}"
UMA_VENV_PATH="${UMA_VENV_PATH:-${MATSIM_DIR}/.venv-uma}"
INSTALL_MACE="${INSTALL_MACE:-0}"
MACE_VENV_PATH="${MACE_VENV_PATH:-${MATSIM_DIR}/.venv-mace}"
RECREATE_ENV="${RECREATE_ENV:-0}"
RECREATE_UMA_ENV="${RECREATE_UMA_ENV:-${RECREATE_ENV}}"
RECREATE_MACE_ENV="${RECREATE_MACE_ENV:-${RECREATE_ENV}}"
SKIP_VLLM="${SKIP_VLLM:-1}"
# Lux stack: HydraGNN's rocm714 installer (rocm/7.14.0) with PyTorch 2.15.0+rocm7.14.
# ROCM_VARIANT=rocm72 selects the older stack (torch 2.14.x); then set TORCH_VERSION accordingly.
ROCM_VARIANT="${ROCM_VARIANT:-rocm714}"
TORCH_VERSION="${TORCH_VERSION:-2.15.0}"
E3NN_VERSION="${E3NN_VERSION:-0.5.1}"   # HydraGNN's installer leaves e3nn unpinned

log() { printf '\033[1;34m[lux-install]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[lux-install]\033[0m %s\n' "$*" >&2; exit 1; }

[[ -f "${MATSIM_DIR}/pyproject.toml" ]] || die "matsim-agents checkout not found: ${MATSIM_DIR}"
command -v git >/dev/null || die "git is required"

checkout_pinned() {  # <dir> <repo> <ref>: clone if absent, then detach at exactly <ref>
    local dir="$1" repo="$2" ref="$3"
    if [[ ! -d "${dir}/.git" ]]; then
        log "Cloning ${repo} into ${dir}"
        git clone --no-checkout "${repo}" "${dir}"
    else
        git -C "${dir}" diff --quiet && git -C "${dir}" diff --cached --quiet \
            || die "checkout has local changes: ${dir}"
    fi
    git -C "${dir}" cat-file -e "${ref}^{commit}" 2>/dev/null || git -C "${dir}" fetch origin "${ref}"
    git -C "${dir}" checkout --detach "${ref}"
    [[ "$(git -C "${dir}" rev-parse HEAD)" == "${ref}" ]] || die "${dir} is not at ${ref}; refusing to continue"
}
checkout_pinned "${HYDRAGNN_DIR}" "${HYDRAGNN_REPO}" "${HYDRAGNN_REF}"
checkout_pinned "${HYDRAGNN_INSTALLER_DIR}" "${HYDRAGNN_INSTALLER_REPO}" "${HYDRAGNN_INSTALLER_REF}"
log "HydraGNN model source ${HYDRAGNN_REF}; installer recipes ${HYDRAGNN_INSTALLER_REF}"

HYDRAGNN_INSTALLER="${HYDRAGNN_INSTALLER_DIR}/scripts/hpc/olcf/lux/installation/install-${ROCM_VARIANT}.sh"
[[ -f "${HYDRAGNN_INSTALLER}" ]] || die "HydraGNN Lux installer not found: ${HYDRAGNN_INSTALLER}"

# HydraGNN's Lux script derives its build root from PWD, while VENV_PATH
# remains authoritative. Keep both the build tree and environment under matsim.
mkdir -p "${INSTALL_ROOT}"
log "Installing HydraGNN and its ROCm/PyG/MPI dependencies first"
(
    cd "${INSTALL_ROOT}"
    VENV_PATH="${VENV_PATH}" RECREATE_ENV="${RECREATE_ENV}" SKIP_VLLM="${SKIP_VLLM}" \
        bash "${HYDRAGNN_INSTALLER}"
)

PYTHON="${VENV_PATH}/bin/python"
[[ -x "${PYTHON}" ]] || die "HydraGNN did not create ${VENV_PATH}"
# HydraGNN's installer installs scipy 1.15.0 and ase 3.26.0; matsim-agents is qualified on these.
SCIPY_VERSION="${SCIPY_VERSION:-1.17.1}"
ASE_VERSION="${ASE_VERSION:-3.29.0}"
log "Pinning e3nn==${E3NN_VERSION} scipy==${SCIPY_VERSION} ase==${ASE_VERSION}"
"${PYTHON}" -m pip install "e3nn==${E3NN_VERSION}" "scipy==${SCIPY_VERSION}" "ase==${ASE_VERSION}"
case "$("${PYTHON}" -c 'import torch; print(torch.__version__)')" in
    "${TORCH_VERSION}"+rocm*) ;;
    *) die "torch is not ${TORCH_VERSION}+rocm*: the ROCm wheel index moved; set TORCH_VERSION or pin it" ;;
esac
log "Installing HydraGNN and matsim-agents wheels into the same environment"
# --no-build-isolation: avoids pip's PEP 517 isolated build env, which needs
# network/TLS to fetch build backends; those backends are pre-installed here
# instead (setuptools/wheel already present for HydraGNN's setup.py).
"${PYTHON}" -m pip install --no-build-isolation --upgrade-strategy only-if-needed --no-deps "${HYDRAGNN_DIR}"
"${PYTHON}" -m pip install --upgrade-strategy only-if-needed "hatchling>=1.21"
"${PYTHON}" -m pip install --no-build-isolation --upgrade-strategy only-if-needed "${MATSIM_DIR}[${MATSIM_EXTRAS}]"
"${PYTHON}" -m pip install --upgrade-strategy only-if-needed hf_transfer
"${PYTHON}" -m pip check
"${PYTHON}" -c "import hydragnn, matsim_agents, torch; print('verified', torch.__version__)"
"${PYTHON}" - <<PYEOF
import ase, e3nn, scipy
want = {"e3nn": (e3nn, "${E3NN_VERSION}"), "scipy": (scipy, "${SCIPY_VERSION}"), "ase": (ase, "${ASE_VERSION}")}
bad = {n: m.__version__ for n, (m, v) in want.items() if m.__version__ != v}
assert not bad, f"version mismatch: {bad}"
PYEOF
if [[ "${INSTALL_UMA}" == "1" || "${INSTALL_MACE}" == "1" ]]; then
    die "UMA/MACE compatibility environments are not wired for Lux; this environment is HydraGNN only"
fi

log "Complete. Activate with: source ${VENV_PATH}/bin/activate  (set MATSIM_PY=${VENV_PATH}/bin/python for campaigns)"
log "HydraGNN source: ${HYDRAGNN_DIR} @ $(git -C "${HYDRAGNN_DIR}" rev-parse HEAD); export HYDRAGNN_ROOT=${HYDRAGNN_DIR} for job scripts"
log "Then verify backends with: matsim-agents capabilities check"
