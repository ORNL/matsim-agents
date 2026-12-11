# HPC platforms index

This page lists the build scripts, launchers, and guides for each facility and
backend. For how the facilities are set up and why their software stacks are
kept separate, start with [Running on DOE supercomputers](guide/hpc.md).

For E4-B HydraGNN execution, use the
[frozen-source cloning and installation requirement](hydragnn-frozen-source.md).
It pins the model-code repository and immutable commit independently of
facility dependency recipes.

See [`hpc-validation.md`](hpc-validation.md) for the validation standard and
current status of each machine/toolchain combination.

## Quick Start by Platform

Use the first-command patterns below from the repository root.

| Platform | First build command | First run command |
|---|---|---|
| Frontier (OLCF, MI250X) | `nohup bash deployments/frontier/setup/build-qe-gpu-frontier.sh > runs/build-qe-gpu-login/build-$(date +%Y%m%d-%H%M%S).log 2>&1 &` | `sbatch deployments/frontier/launchers/run-pw-gpu-frontier.sh path/to/your.in` |
| Aurora (ALCF, PVC) | `bash deployments/aurora/setup/build-qe-gpu-aurora.sh` | `bash deployments/aurora/launchers/run-pw-gpu-aurora.sh path/to/pw.in` |
| Perlmutter (NERSC, A100) | `nohup bash deployments/perlmutter/setup/build-qe-gpu-perlmutter.sh > runs/build-qe-gpu-login/build-$(date +%Y%m%d-%H%M%S).log 2>&1 &` | `./deployments/perlmutter/launchers/run-pw-gpu-perlmutter.sh path/to/pw.in` |
| Lux (OLCF, MI355X) | `PREPARE_ONLY=1 bash deployments/lux/setup/build-qe-gpu-lux.sh && NCORES=16 bash deployments/lux/setup/build-qe-gpu-lux.sh` | `sbatch -A <account> deployments/lux/launchers/run-pw-gpu-lux.sh path/to/pw.in` |

If you need full context (toolchain pins, overrides, troubleshooting), continue
to the detailed per-platform sections below.

As an optional alternative to manual `sbatch`/`qsub`, jobs can also be submitted
through the [DOE IRI Facility API](iri.md).

## Quantum ESPRESSO (DFT) by platform

### Frontier (OLCF, AMD MI250X)

- Guide: [docs/quantum-espresso-frontier.md](quantum-espresso-frontier.md)
- Build script: [deployments/frontier/setup/build-qe-gpu-frontier.sh](../deployments/frontier/setup/build-qe-gpu-frontier.sh)
- Launcher: [deployments/frontier/launchers/run-pw-gpu-frontier.sh](../deployments/frontier/launchers/run-pw-gpu-frontier.sh)

Highlights:

- OpenMP target offload to gfx90a
- pinned module/toolchain recipe with Frontier-specific workarounds

### Aurora (ALCF, Intel PVC)

- Guide: [docs/quantum-espresso-aurora.md](quantum-espresso-aurora.md)
- Build script: [deployments/aurora/setup/build-qe-gpu-aurora.sh](../deployments/aurora/setup/build-qe-gpu-aurora.sh)
- Launcher: [deployments/aurora/launchers/run-pw-gpu-aurora.sh](../deployments/aurora/launchers/run-pw-gpu-aurora.sh)

Highlights:

- QE CMake GPU flags: `QE_GPU="openmp;oneapi"`, `QE_GPU_ARCHS=intel_gpu_pvc`
- validated repository run with full install to `external/quantum-espresso/install-gpu/`

### Perlmutter (NERSC, NVIDIA A100)

- Guide: [docs/quantum-espresso-perlmutter.md](quantum-espresso-perlmutter.md)
- Build scripts overview: [deployments/perlmutter/setup/QE-BUILD-GUIDE.md](../deployments/perlmutter/setup/QE-BUILD-GUIDE.md)
- Setup docs: [deployments/perlmutter/setup/README.md](../deployments/perlmutter/setup/README.md)
- Launcher: [deployments/perlmutter/launchers/run-pw-gpu-perlmutter.sh](../deployments/perlmutter/launchers/run-pw-gpu-perlmutter.sh)

Highlights:

- NVIDIA-focused GPU build flow (A100/sm_80)
- Frontier-style phased setup for reproducibility

### Lux (OLCF, AMD MI355X)

- Guide: [docs/quantum-espresso-lux.md](quantum-espresso-lux.md)
- Build script: [deployments/lux/setup/build-qe-gpu-lux.sh](../deployments/lux/setup/build-qe-gpu-lux.sh)
- CPU companion build: [deployments/lux/setup/build-qe-cpu-lux.sh](../deployments/lux/setup/build-qe-cpu-lux.sh)
- Launcher: [deployments/lux/launchers/run-pw-gpu-lux.sh](../deployments/lux/launchers/run-pw-gpu-lux.sh)
  (finds `pw.x` under `install-gpu/bin`, else the newest `release/*-gpu-*/bin`)
- Python environment: `bash deployments/lux/setup/install.sh` builds the HydraGNN
  `.venv`. The model source is the frozen HydraGNN commit `81d5b883` from
  [hydragnn-frozen-source.md](hydragnn-frozen-source.md), cloned to `HydraGNN-e4b-frozen-81d5b883`.
  The installer is self-contained: the whole recipe (conda env, ROCm PyTorch, ROCm PyG forks, mpi4py,
  ADIOS2, DDStore, DeepHyper, GPTL) is in that script and uses no HydraGNN installer. Versions:
  torch `2.15.0+rocm7.14` (`rocm/7.14.0`), e3nn 0.5.1, scipy 1.17.1, ase 3.29.0, numpy 2.4.6, each
  verified at the end.
  Lux compute nodes have no outbound network, so run the installer on a login node (or pre-download
  packages); a `salloc` job stalls on `conda.anaconda.org`.
- Runtime integration: `lux` is a resource preset (8 devices per node, `ROCR_VISIBLE_DEVICES`
  masks); step wrappers `_qe-step-lux.sh` (pw.x) and `_qe-neb-step-lux.sh` (neb.x launcher prefix);
  active-learning orchestrator `run-active-learning-lux.sh` with
  `deployments/lux/resources/active-learning.yaml`. These have been checked with stubbed `srun`
  tests only; they have not been run on Lux hardware.

Highlights:

- OpenMP target offload to gfx950 with AMD LLVM Flang (no Cray environment),
  from QE's `develop_omp5` branch plus a Lux toolchain patch; `pw.x`, `neb.x`,
  `ph.x`, `hp.x`, `pp.x`, `dos.x`, `projwfc.x`, and `bands.x` only
- CPU-only companion build of the same source for `q2r.x`, `matdyn.x`,
  `dynmat.x`, and `epw.x`
- GPU kernel dispatches verified with `rocprofv3` on every rank of one- and
  two-node runs, and with the shared `rocm-smi` telemetry; SCF, NEB, phonon,
  and Hubbard-parameter results match a CPU build (the post-processing tools
  compute on the CPU)
- performance not yet qualified, GPU-aware MPI disabled (use k-point pools or
  NEB images), and matsim-agents integration not yet run on hardware

## VASP by platform

VASP installations, licensing, and runtime selection common to all platforms
are described in [VASP installations and runtime](vasp-hpc-runtime.md).

### Frontier (OLCF, AMD MI250X)

- Build script: [deployments/frontier/setup/build-vasp-gpu-frontier.sh](../deployments/frontier/setup/build-vasp-gpu-frontier.sh)
- Launchers: [deployments/frontier/launchers/run-vasp-gpu-frontier.sh](../deployments/frontier/launchers/run-vasp-gpu-frontier.sh) (standalone), [deployments/frontier/launchers/_vasp-step-frontier.sh](../deployments/frontier/launchers/_vasp-step-frontier.sh) (AL loop DFT step)

### Aurora (ALCF, Intel PVC)

- Guide: [docs/vasp-aurora.md](vasp-aurora.md)
- Build script: [deployments/aurora/setup/build-vasp-gpu-aurora.sh](../deployments/aurora/setup/build-vasp-gpu-aurora.sh)

Highlights:

- documents the exact VASP 6.6.0 makefile lineage used on Aurora
- records that the build started from `arch/makefile.include.oneapi_omp_off`
- uses one Aurora script invocation to build `vasp_std`, `vasp_gam`, and `vasp_ncl`
- keeps only build provenance in git, not the proprietary VASP source tree

### Perlmutter (NERSC, NVIDIA A100)

- Guide: [docs/vasp-perlmutter.md](vasp-perlmutter.md)
- Build script: [deployments/perlmutter/setup/build-vasp-gpu-perlmutter.sh](../deployments/perlmutter/setup/build-vasp-gpu-perlmutter.sh)
- Launchers: [deployments/perlmutter/launchers/run-vasp-gpu-perlmutter.sh](../deployments/perlmutter/launchers/run-vasp-gpu-perlmutter.sh) (standalone / warm-start), [deployments/perlmutter/launchers/_vasp-step-perlmutter.sh](../deployments/perlmutter/launchers/_vasp-step-perlmutter.sh) (AL loop DFT step)

Highlights:

- OpenACC GPU port built with NVHPC 25.5 / CUDA 12.9, `cray-mpich/8.1.30`, netlib scaLAPACK
- catalogues every runtime fix: NCCL P2P/SHM disable, CUDA-aware MPI, NVHPC `qd` libs, `--exclusive` multi-node dispatch, per-case `nodes_per_job`, and `resume`-state hygiene
- explains how to verify a single-point SCF actually converged (`TOTEN` / `E0=` / `</modeling>`, not `reached required accuracy`)

## vLLM inference serving by platform

### Aurora (ALCF, Intel PVC)

- Full guide (install, challenges, fixes): [docs/vllm-aurora.md](vllm-aurora.md)
- Stack verification script: [deployments/aurora/setup/install-vllm-xpu-aurora.sh](../deployments/aurora/setup/install-vllm-xpu-aurora.sh)
- Single-node smoke test: [deployments/aurora/smoke-tests/smoke-vllm-singlenode-aurora.sh](../deployments/aurora/smoke-tests/smoke-vllm-singlenode-aurora.sh)
- Multi-node serve job: [deployments/aurora/jobs/job-serve-multinode-vllm-aurora.sh](../deployments/aurora/jobs/job-serve-multinode-vllm-aurora.sh)

Highlights:

- `frameworks/2025.3.1` ships vLLM 0.15.0+xpu + PyTorch 2.10 (XPU) — no source build needed
- SIGSEGV in vLLM's model-registry subprocess fixed via `aurora_vllm_entrypoint.py`
  (sets `ONEAPI_DEVICE_SELECTOR=opencl:cpu` for the registry child process)
- Server must be launched via `mpiexec -n 1 --ppn 1` for PALS device-fabric permissions
- Do **not** pin NumPy to 1.x on Aurora. HydraGNN now pins NumPy 2.4.6;
  its installer shadows the frameworks module's NumPy 2.2.6 while preserving
  the required 2.x ABI.
- Smoke test confirmed passing: job 8506887, May 25 2026

### Frontier (OLCF, AMD MI250X)

See the Frontier vLLM smoke test: [deployments/frontier/smoke-tests/smoke-vllm-singlenode-frontier.sh](../deployments/frontier/smoke-tests/smoke-vllm-singlenode-frontier.sh)

### Lux (OLCF, AMD MI355X)

Same recipe as Frontier (vLLM built from source against ROCm 7.2 torch 2.14.0, isolated `.venv-vllm`,
tvm-ffi prebuild), targeting gfx950 on ROCm 7.2.4. Lux builds vLLM v0.35.0 rather than Frontier's
v0.20.0, because v0.20.0 does not serve the 2026 architectures (Muse Spark, DeepSeek V4.1, Kimi K3.1,
GLM-5.3-Flash, Gemma 4 12B):

1. `SLURM_ACCOUNT=<allocation> bash deployments/lux/setup/install-vllm-rocm72-lux.sh` on a login node;
   it submits [build-vllm-rocm72-lux.sh](../deployments/lux/setup/build-vllm-rocm72-lux.sh).
2. `PROJECT_ROOT=$PWD sbatch -A <allocation> deployments/lux/setup/prebuild-tvm-ffi-lux.sh`
3. Download weights on a login node (compute nodes have no outbound network):
   [download-open-models-lux.sh](../deployments/lux/download/download-open-models-lux.sh).
4. `PROJECT_ROOT=$PWD sbatch -A <allocation> deployments/lux/smoke-tests/smoke-vllm-singlenode-lux.sh`
   serves a small local model and checks one chat answer.
5. `PROJECT_ROOT=$PWD sbatch -A <allocation> deployments/lux/jobs/job-llm-check-lux.sh` serves the
   model through [vllm-server-lux.sh](../deployments/lux/launchers/vllm-server-lux.sh) and runs the
   six-stage LLM check.

## LLM and model-serving docs on HPC

- Model download and resumable background transfer guide:
  [docs/model-download.md](model-download.md)
- Local backend comparison for HPC planning:
  [docs/llm-backends-comparison.md](llm-backends-comparison.md)

## Suggested starting points

- Building QE on your target machine: start with the platform QE guide above.
- Running matsim-agents with local models on HPC: read
  [docs/model-download.md](model-download.md) first, then use your platform
  setup scripts under `deployments/<platform>/setup/`.
