# Sourced by the Lux QE launchers (_lux-qe-env.sh, run-pw-gpu-lux.sh, _qe-step-cpu-lux.sh) after the module stack loads.
# Multi-node UCX settings; a value already in the environment wins. Not executable on its own.
#
# Keep the site NIC pinning: with SLURM_UCX_PINNING_ENABLE=0 UCX also used the frontend bnxt_re0 NIC and a 4-node
# neb.x froze in alltoall. With pinning, the unbounded UCX registration cache exhausted the ionic NIC's 32767 memory
# regions (ibv_reg_mr EINVAL after 5-10 NEB iterations); a cap releases old entries.
export SLURM_UCX_PINNING_ENABLE="${SLURM_UCX_PINNING_ENABLE:-1}"
export UCX_RCACHE_MAX_REGIONS="${UCX_RCACHE_MAX_REGIONS:-2048}"
export UCX_RCACHE_MAX_SIZE="${UCX_RCACHE_MAX_SIZE:-4G}"
export UCX_RCACHE_MAX_UNRELEASED="${UCX_RCACHE_MAX_UNRELEASED:-512M}"
