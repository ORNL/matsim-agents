# Sourced by the Lux QE step launchers: module stack and runtime settings of the Lux GPU build
# (deployments/lux/setup/build-qe-gpu-lux.sh; same defaults as run-pw-gpu-lux.sh).
# Not executable on its own.
if command -v module >/dev/null 2>&1; then
  :
elif [[ -f /usr/share/lmod/lmod/init/bash ]]; then
  # shellcheck disable=SC1091
  source /usr/share/lmod/lmod/init/bash
fi

ROCM_MODULE="${ROCM_MODULE:-rocm/7.2.4}"
AMD_LLVM_MODULE="${AMD_LLVM_MODULE:-amd-llvm/7.2.4}"
MPI_MODULE="${MPI_MODULE:-openmpi/5.0.10}"
FFTW_MODULE="${FFTW_MODULE:-amdfftw/5.3}"
AMDBLIS_MODULE="${AMDBLIS_MODULE:-amdblis/5.3}"
AMDLIBFLAME_MODULE="${AMDLIBFLAME_MODULE:-amdlibflame/5.3}"

# The driver shell runs a Python venv; its libraries must not shadow the QE build's.
unset LD_LIBRARY_PATH LD_PRELOAD VLLM_CUDART_SO_PATH PYTHONPATH

module reset
module load "${ROCM_MODULE}"
module load "${AMD_LLVM_MODULE}"
module load "${MPI_MODULE}"
module load "${FFTW_MODULE}"
module load "${AMDBLIS_MODULE}"
module load "${AMDLIBFLAME_MODULE}"

# One MPI rank per GPU. GPU-aware MPI is off on Lux, so spread work with k-point pools (pw.x -nk) or
# NEB images (neb.x -ni), not plane-wave parallelism.
export OMP_TARGET_OFFLOAD="${OMP_TARGET_OFFLOAD:-MANDATORY}"
export OMP_STACKSIZE="${OMP_STACKSIZE:-512M}"

# Multi-node QE (NEB on 4 nodes, 2026-12). Keep the site NIC pinning: with SLURM_UCX_PINNING_ENABLE=0 UCX also used
# the frontend bnxt_re0 NIC and NEB froze in alltoall. With pinning, the unbounded UCX registration cache exhausted
# the ionic NIC's 32767 memory regions (ibv_reg_mr EINVAL after 5-10 NEB iterations); a cap releases old entries.
export SLURM_UCX_PINNING_ENABLE="${SLURM_UCX_PINNING_ENABLE:-1}"
export UCX_RCACHE_MAX_REGIONS="${UCX_RCACHE_MAX_REGIONS:-2048}"
export UCX_RCACHE_MAX_SIZE="${UCX_RCACHE_MAX_SIZE:-4G}"
export UCX_RCACHE_MAX_UNRELEASED="${UCX_RCACHE_MAX_UNRELEASED:-512M}"
