# Perlmutter Setup Scripts for matsim-agents

This directory contains setup scripts for running matsim-agents on NERSC's Perlmutter supercomputer.

This implementation mirrors the methodology used for Frontier, providing both quick-setup and full-installation options.

The single full-install entry point is:

```bash
bash deployments/perlmutter/setup/install.sh
```

It clones/updates `ORNL/HydraGNN`, runs HydraGNN's current Perlmutter installer,
then installs and verifies matsim-agents in that environment.

## GPU Primitive Qualification

Submit the shared Torch/PyG device smoke test from a Perlmutter GPU allocation:

```bash
PROJECT_ROOT="$PWD" sbatch -A <allocation> \
  deployments/perlmutter/jobs/job-qualify-torch-pyg-perlmutter.sh
```

It exercises Torch arithmetic, PyG scatter/pooling and gradients, and
`torch_scatter` add/sum/mean on CUDA GPUs. This is a backend primitive check;
Perlmutter's checkpoint-backed model qualifications provide a separate
model-level tier. The report is saved to
`.hpc-build/perlmutter/qualification/<job-id>/torch-pyg.json` by default; set
`QUALIFICATION_OUTPUT` to choose another location.

## Model Download Safety Policy

See the canonical cross-platform policy in `docs/model-download-safety.md`.

Perlmutter download entry points:

- `deployments/perlmutter/download/download-models-perlmutter.sh` (full set, gated models optional via token)
- `deployments/perlmutter/download/download-open-models-perlmutter.sh` (open-access set)

## Scripts

### Installation Approach

You have two options:

#### Option 1: Quick Setup (Activate Installer-Created Environment)
Use the **quick setup** script to activate the matsim-owned environment created by the installer.

**Best for:** Development, testing, and repeated runs after installation

```bash
source setup_matsim_perlmutter.sh [--gpu]
```

#### Option 2: Fresh Installation (Always Recreates Environment)
Use the **full installation** script to recreate the HydraGNN-aligned conda environment.

**Best for:** Reproducible installs aligned with HydraGNN runtime expectations

```bash
bash install.sh
```

---

## Script Details

### `perlmutter-module-stack.sh`
Loads the necessary Perlmutter module stack for CPU and GPU computing.

**Functions:**
- `load_perlmutter_modules()` - Load standard Perlmutter CUDA stack (CPU)
- `load_perlmutter_modules_gpu()` - Load modules for GPU (A100) compute nodes

**Module Stack Includes:**
- Cray Programming Environment (cpe/24.07)
- GNU compiler suite (PrgEnv-gnu/8.5.0)
- Cray MPI (cray-mpich/8.1.30)
- CUDA toolkit (12.9)
- Modern GCC compiler (gcc-native/13.2)
- CMake, Conda, and build tools

### `setup_matsim_perlmutter.sh` (Quick Setup)
Quickly activates the pre-configured matsim environment:
1. Loads Perlmutter modules
2. Activates `$MATSIM_DIR/.venv` (or `MATSIM_PERLMUTTER_VENV`)
3. Sets up PYTHONPATH for matsim-agents

**Usage:**
```bash
# CPU-only
source setup_matsim_perlmutter.sh

# With GPU support
source setup_matsim_perlmutter.sh --gpu
```

**Environment used:** 
```
$MATSIM_DIR/.venv
```

### `install.sh` (Fresh Installation)
Canonical installation that creates the Perlmutter environment used at runtime:

**Phase 1:** Run HydraGNN Perlmutter installer (delegated build of CUDA/PyTorch/PyG stack)
**Phase 2:** Activate resulting env and install matsim-agents + runtime extras

**Usage:**

First-time full installation (creates new environment):
```bash
bash install.sh
```

**Customization via environment variables:**
```bash
# Custom environment location
VENV_PATH=/custom/path bash install.sh

# Runtime setup override (quick setup script)
MATSIM_PERLMUTTER_VENV=/custom/path source setup_matsim_perlmutter.sh --gpu

# Add FairChem/UMA and the isolated MACE compatibility environment
INSTALL_UMA=1 INSTALL_MACE=1 bash install.sh

# Add the isolated vLLM serving environment
INSTALL_VLLM=1 bash install.sh
```

**Advanced module/path overrides (forwarded to the delegated HydraGNN installer):**
```bash
# Override where module-init scripts are sourced from
MODULES_SH_PATH=/etc/profile.d/modules.sh \
LMOD_INIT_BASH_PATH=/usr/share/lmod/lmod/init/bash \
MODULES_INIT_BASH_PATH=/usr/share/Modules/init/bash \
bash install.sh

# Override Perlmutter module names/versions used by HydraGNN installer
PERLMUTTER_CPE_MODULE=cpe/24.07 \
PERLMUTTER_PRGENV_MODULE=PrgEnv-gnu/8.5.0 \
PERLMUTTER_MPICH_MODULE=cray-mpich/8.1.30 \
PERLMUTTER_ACCEL_MODULE=craype-accel-nvidia80 \
PERLMUTTER_GCC_MODULE=gcc-native/13.2 \
PERLMUTTER_CONDA_PRIMARY_MODULE=conda/Miniforge3-24.11.3-0 \
bash install.sh
```

These overrides are optional and mainly useful when site module paths or
module names differ from the defaults.

**Running as a Slurm batch job (recommended over a login-node build):**

`install.sh` compiles mpi4py/ADIOS2/GPTL and builds several large Python
environments; this is heavy, long-running CPU work that NERSC's login-node
watchdog can silently kill if run there directly. Use the batch wrapper
instead, which also pins the module versions needed for the CUDA 13 PyTorch
wheels (`cray-mpich/9.1.0` — the default `cray-mpich/8.1.30`'s GTL library
only supports CUDA 12 and breaks the mpi4py build):

```bash
sbatch -A "${SLURM_ACCOUNT:?export SLURM_ACCOUNT}" \
  deployments/perlmutter/setup/install-hydragnn-env-perlmutter.sh
```

NERSC-specific gotcha if you submit your own `sbatch`/`salloc` for this instead:
submitting with `-q gpu_premium`/`-q gpu_shared`/etc. together with `-C gpu`
is rejected by NERSC's submit filter ("Job request does not match any
supported policy"). Use the generic QOS name without the `gpu_` prefix
(`-q premium`, `-q shared`, ...) together with `-C gpu`; NERSC's filter maps
it to the correct `gpu_*` QOS internally.

Note HydraGNN's installer unconditionally recreates its venv from scratch on
every run, so there is no incremental resume — a full rebuild has taken
anywhere from ~3.5 to 8+ hours depending on which compute node is assigned.

**Packages installed by the script (high level):**
- Core HydraGNN + PyTorch/PyG stack (via delegated HydraGNN installer)
- matsim-agents (non-editable wheel install)
- Core runtime/test dependencies (`langchain-core`, `pytest`, `pytest-cov`)
- HydraGNN runtime dependencies (`scikit-learn==1.7.2`, `vesin==0.4.2`)
- `huggingface_hub` (includes `hf` CLI for resumable model downloads)
- `transformers` + `accelerate`
- `fairchem-core` (UMA MLIP backend) in `$MATSIM_DIR/.venv-uma` unless
  `INSTALL_UMA=0`
- `mace-torch==0.3.16` in `$MATSIM_DIR/.venv-mace` unless
  `INSTALL_MACE=0`
- Optional: `vllm` in `$MATSIM_DIR/venv_vllm` when `INSTALL_VLLM=1`

**Install root + environment path (default):**
```
INSTALL_ROOT = $MATSIM_DIR/.hpc-build/perlmutter
VENV_PATH    = $MATSIM_DIR/.venv
```
`INSTALL_ROOT` owns HydraGNN dependency build trees (ADIOS2, MPI4PY, DDStore,
GPTL, DeepHyper, and PyG). `VENV_PATH` independently names the Python
environment owned by matsim-agents. Both defaults remain inside this checkout.
`VENV_PATH` defaults to `$MATSIM_DIR/.venv`; override it alone only to place the
environment elsewhere (build dependencies remain under `INSTALL_ROOT`).

Quick setup (`setup_matsim_perlmutter.sh`) activates `matsim-agents/.venv`, or
the explicit `MATSIM_PERLMUTTER_VENV` override. It does not search legacy paths.
For batch work, submit one of the explicit jobs under
`deployments/perlmutter/jobs/`.

### `test_matsim_perlmutter.sh`
Comprehensive test suite validating the complete environment:
- Module loading
- Python environment verification
- PyTorch + CUDA availability
- Package imports (HydraGNN, matsim-agents)
- GPU information

**Usage:**
```bash
bash test_matsim_perlmutter.sh
```

---

## Runtime launchers and smoke tests

Once the environment is installed, the following script directories provide
ready-to-submit Slurm jobs that mirror the Frontier set:

### `deployments/perlmutter/launchers/`
| Script | Purpose |
|---|---|
| `run-pw-gpu-perlmutter.sh` | QE `pw.x` GPU launcher used by `MATSIM_QE_LAUNCHER`. Loads NVHPC 25.5 (CUDA 12.9, matches the PyTorch wheel) inside its own subshell, `srun`s with `--gpus-per-node=4 --gpu-bind=closest`, 4 ranks × 16 OMP threads. |
| `run-qe-warmstart-benchmark-perlmutter.sh` | SBATCH wrapper for `tests/integration/test_qe_warmstart.py` (HydraGNN warm-start vs `pw.x` cold-start). Exports the `MATSIM_QE_*` and `MATSIM_HYDRAGNN_*` env vars; restrict fixtures via `FIXTURES=Si_diamond,...`. |
| `launch-test-all-models-perlmutter.sh` | Sequentially submits one single-node smoke job per local HF model under `$PROJ/models/`. Skips models without a local directory; retries on QOS-limit errors. |
| `launch-test-multinode-perlmutter.sh` | 2-node TP smoke test for the largest models (Qwen2.5-72B, Mixtral-8x22B). |
| `launch-test-singlenode-resume-perlmutter.sh` | Resumes a partial single-node sweep. Optional `RESUME_AFTER_JOBID=<jid>` blocks until the in-flight job clears; `RESUME_MODELS="A,B"` whitelists. |
| `run-vasp-gpu-perlmutter.sh` | VASP GPU launcher used by `MATSIM_VASP_LAUNCHER`. Sources `perlmutter-module-stack.sh` (`load_perlmutter_modules_nvidia`), enables `MPICH_GPU_SUPPORT_ENABLED=1`, `srun`s with `--gpus-per-node=4 --gpu-bind=closest`, defaults to 4 ranks × 16 OMP threads. Reads `VASP_VARIANT=std\|gam\|ncl`, `VASP_BIN`, `NRANKS`, `OMP_NUM_THREADS`, `GPUS_PER_NODE`. Multi-node-ready (works in any `salloc`/`sbatch` allocation, adds `-N1` only when run outside Slurm). |

QE GPU test jobs set `MATSIM_QE_GPU_TELEMETRY_DIR`; the launcher samples
`nvidia-smi` during each QE step and fails if no GPU utilization or device
memory use is observed. Multi-node tests sample each allocated node and retain
the per-step logs under that directory.

### `deployments/perlmutter/smoke-tests/`
| Script | Purpose |
|---|---|
| `smoke-transformers-perlmutter.sh` | Single-node HuggingFace smoke (uses `matsim_agents.backends.llm.get_chat_model`, provider `huggingface`, `device_map="auto"` over the 4 A100s). |
| `smoke-transformers-multinode-perlmutter.sh` | Multi-node HuggingFace smoke. Pure `srun + torch.distributed` (no `torchrun` nesting, no DeepSpeed). Uses `transformers`' `tp_plan="auto"` tensor-parallel sharding over NCCL on Slingshot. |
| `_torchrun_smoke_loader.py` | Companion loader: reads `RANK`/`LOCAL_RANK`/`WORLD_SIZE`, calls `dist.init_process_group("nccl")`, loads the model with `tp_plan="auto"` (≥ 2 ranks) or `device_map="auto"` (1 rank), runs a one-shot generate and prints from rank 0. |

### `deployments/perlmutter/jobs/`
| Script | Purpose |
|---|---|
| `job-discovery-chat-perlmutter.sh` | End-to-end discovery validation: **Phase A** runs `matsim-agents chat` with the HF provider against Qwen2.5-72B + the selected MLIP (`MLIP_CONFIG`, default HydraGNN; FIRE relaxation, 64+ atoms, 2 orderings). **Phase B** runs the QE warm-start `pytest` with the cu129-aligned `pw.x`. Toggle phases via `SKIP_LLM=1` / `SKIP_QE=1`. |
| `job-single-relaxation-perlmutter.sh` | Runs the typed `matsim-agents run` (relax config) contract through the shared deployment runner. |
| `job-active-learning-uq-perlmutter.sh` | Production `matsim-agents al run` workflow: MD sampling → acquisition → one selected DFT labeller → labelled dataset; retraining is opt-in. |
| `job-llm-check-perlmutter.sh` | Dedicated live-vLLM deployment qualification: owns server startup/readiness/cleanup, runs all six `matsim-agents run` (llm-check config) stages, and optionally launches the live scientific portability suite. |
| `job-qe-warmstart-perlmutter.sh` | QE warm-start benchmark job: exercises the HydraGNN-preconditioned `pw.x` cold-vs-warm convergence test via `tests/integration/test_qe_warmstart.py`. |
| `job-serve-multinode-perlmutter.sh` | Serves one model across an `-N`-node allocation via Ray + `vllm serve` (TP = nodes × 4); `-N 1` skips Ray. Stays alive until the job time limit. |
| `job-all-local-model-debate-perlmutter.sh` | Starts the seven Perlmutter-compatible local catalog models in one 15-node allocation, waits for every endpoint, and runs the two-round scientific debate. DeepSeek-V3.2, Devstral-2, and Mistral-Large-3 are excluded for the compatibility reasons below. |
| `job-al-debate-portability-perlmutter.sh` | Same 15-node, seven-model debate panel plus a 16th dedicated node that runs a real UMA+QE active-learning iteration on the benchmark Si cell first; the debate then argues from that loop's labelled DFT evidence instead of the synthetic thermoelectric prompt (`benchmarks/portability/active_learning_scientific_debate.py`). |
| `job-campaign-formula-discovery-all-models-perlmutter.sh` | Runs a bounded, resumable Nb-Ta-O campaign: 15 nodes serve the seven-model panel while a dedicated 16th node performs UMA phase exploration, UMA-MD acquisition, QE labelling, DFT relaxation, convex-hull ranking, and consensus-gated evidence reviews. The job generates bcc Nb, bcc Ta, and spin-polarized boxed O2 bootstrap references and records their method signature; set `MATSIM_CAMPAIGN_DFT_REFINE=0` to disable this stage. These bootstrap references support campaign steering, not publication thermochemistry without convergence and reference-correction studies. Set `MATSIM_CAMPAIGN_RETRAIN=1` to fine-tune the selected MLIP (`mlip.fine_tuner`, optionally through `MATSIM_CAMPAIGN_TRAIN_LAUNCHER=deployments/perlmutter/launchers/_mlip-train-step-perlmutter.sh`); separately set `MATSIM_CAMPAIGN_PROMOTE_MODEL=1` to approve checkpoint promotion and post-training reevaluation. |
| `job-campaign-formula-discovery-all-models-vasp-perlmutter.sh` | Runs the same seven-model Nb-Ta-O campaign with VASP 6.6.1/PBE.64 for AL labels, DFT relaxations, elemental references, and hull feedback. Defaults to the repository GPU build and POTCAR tree; override them with `MATSIM_VASP_BIN` and `MATSIM_VASP_POTCAR_DIR`. |
| `submit-all-model-debate-perlmutter.sh` | Submits `job-serve-multinode-perlmutter.sh` once per `open-model-catalog.json` entry with the right `--nodes` and `SERVE_EXTRA_ARGS`; prints the `base_url_env` export lines to wire up once each job is running. |

`campaign_execute.py` takes the active-learning configuration with
`--al-config FILE`; `--mlip-config FILE` (a YAML with an `mlip:` block, e.g.
`examples/mlip/mace-omat-0-medium.yaml`) replaces that configuration's model, as
for `matsim-agents al run`. The campaign launchers forward the optional
`MLIP_CONFIG` environment variable as `--mlip-config` and pick the campaign venv
and run name from its backend. `campaign_execute.py` selects QE or VASP
refinement from the active-learning configuration's `dft.backend`. Both paths reuse the matching numerical inputs
and launcher contract. Reference-energy sets persist their backend and cannot
be reused after a QE/VASP switch; generate a new backend-specific reference
manifest with `prepare_nb_ta_o_references.py --backend qe|vasp`.

Submit the VASP campaign with:

```bash
PROJECT_ROOT=$PWD sbatch -A m5216_g -q premium \
  deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-vasp-perlmutter.sh
```

### vLLM model limitations on Perlmutter

Perlmutter GPU nodes provide NVIDIA A100 accelerators (Ampere, compute
capability 8.0). DeepSeek-V3.2 cannot be served there with the supported vLLM
0.29.0 environment: vLLM hard-codes this model to use DeepSeek Sparse Attention
through a sparse MLA backend, and every available sparse MLA kernel requires a
Hopper or Blackwell GPU. Adding A100 nodes or reducing model context does not
fix this architecture-level incompatibility. The failure occurs during engine
initialization as `No valid attention backend found` with
`use_sparse=True` and `compute capability not supported`.

Devstral-2 also fails on Perlmutter A100s: its checkpoint is FP8-quantized
(`config.json` -> `quantization_config.quant_method: "fp8"`), and vLLM's
CUTLASS `scaled_mm_sm80_epilogue` kernel crashes during the engine's memory-
profiling pass (`RuntimeError: Worker failed with error
'cutlass_scaled_mm_sm80_epilogue, .../scaled_mm_c2x.cu:89, '`) because A100
lacks native FP8 tensor-core support. Observed in job `58627251`; the crash
killed the whole coordinated allocation because the launcher fails fast on any
single model's server exiting. Full traceback preserved in that job's
`runs/vllm-coordinated-devstral-2-<jobid>/vllm-serve.log` (the tailed 60 lines
in `.err` do not include it -- read the full log on CFS instead).

The coordinated Perlmutter debate therefore passes
`--exclude-model deepseek-v3.2 --exclude-model devstral-2`; the result records
this separately under `runtime_excluded_models`. This is a Perlmutter runtime
exclusion rather than a global catalog policy, so facilities with Hopper or
Blackwell GPUs may still qualify DeepSeek-V3.2 and Devstral-2. Mistral-Large-3
remains globally debate-disabled because vLLM 0.29.0's Pixtral integration is
incompatible with the shared transformers 5.17.0 environment.

### Submission examples
```bash
# Single-node HF smoke (Qwen2.5-72B by default; override via MATSIM_MODEL_DIR)
sbatch deployments/perlmutter/smoke-tests/smoke-transformers-perlmutter.sh

# Multi-node TP smoke (2 nodes × 4 A100s = 8 ranks, NCCL over Slingshot)
sbatch deployments/perlmutter/smoke-tests/smoke-transformers-multinode-perlmutter.sh

# Sweep all local models, one job at a time
nohup bash deployments/perlmutter/launchers/launch-test-all-models-perlmutter.sh \
  > $PROJ/runs/launch-test-all-pm.log 2>&1 &

# QE warmstart benchmark (defaults to FIXTURES=Si_diamond)
sbatch deployments/perlmutter/launchers/run-qe-warmstart-benchmark-perlmutter.sh

# Full discovery validation (LLM + HydraGNN + QE)
sbatch deployments/perlmutter/jobs/job-discovery-chat-perlmutter.sh

# Qualify one live vLLM deployment inside its compute allocation
PROJECT_ROOT=$PWD sbatch -A <allocation> \
  deployments/perlmutter/jobs/job-llm-check-perlmutter.sh

# Coordinated 15-node debate across all Perlmutter-compatible local models.
# PROJECT_ROOT is required -- Slurm spools the script, so it cannot self-locate
# the checkout; omitting it fails the job in seconds with no servers started.
PROJECT_ROOT=$PWD sbatch -A <allocation> -q premium \
  deployments/perlmutter/jobs/job-all-local-model-debate-perlmutter.sh
```

All these scripts source `perlmutter-module-stack.sh` (`load_perlmutter_modules_gpu`)
and activate the same matsim-owned `.venv` produced by `install.sh`,
so they inherit the unified HydraGNN-aligned toolchain (`cudatoolkit/12.9`,
`gcc-native/13.2`, torch `2.11.0+cu129`).

---

## UMA MLIP Backend (fairchem-core)

`matsim-agents` supports a second MLIP backend — Meta's Universal Model for Atoms
(UMA) — via `matsim_agents.backends.mlip.calculator.build_uma_calculator`,
selected by an `mlip:` block with `backend: uma` (for example
`examples/mlip/uma-s-1p1-omat.yaml`, passed with `--mlip-config`, or
`UMAConfig` as `RelaxStructureInput.mlip`). The backend requires
`fairchem-core`.

### Compatibility environment

HydraGNN requires PyTorch 2.14, while `fairchem-core==2.22.0` requires
PyTorch 2.13. The installer therefore keeps HydraGNN in `$MATSIM_DIR/.venv`
and creates the independently resolved UMA environment at
`$MATSIM_DIR/.venv-uma`. Both environments remain owned by matsim-agents.

### Installation

```bash
INSTALL_UMA=1 bash deployments/perlmutter/setup/install.sh
```

This installs and import-checks FairChem in `$MATSIM_DIR/.venv-uma`.

### Running UMA jobs

UMA benchmark jobs activate the compatibility environment:

```bash
# In a job script or interactive session:
source $MATSIM_DIR/.venv-uma/bin/activate

# Active-learning launchers pick the venv from the backend of MLIP_CONFIG;
# MATSIM_FAIRCHEM_VENV overrides the UMA venv path:
export MLIP_CONFIG=$MATSIM_DIR/examples/mlip/uma-s-1p1-omat.yaml
export MATSIM_FAIRCHEM_VENV=$MATSIM_DIR/.venv-uma
```

The UMA warm-start tests (`test_uma_warmstart.py`, `test_uma_vasp_warmstart.py`)
run in this environment.

### MACE compatibility environment

Upstream `mace-torch==0.3.16` declares `e3nn==0.4.4`; HydraGNN declares
`e3nn==0.5.1`. Because pip cannot satisfy both exact pins in one environment,
request MACE through the same facility installer:

```bash
INSTALL_MACE=1 bash deployments/perlmutter/setup/install.sh
source $MATSIM_DIR/.venv-mace/bin/activate
```

The MACE environment inherits Perlmutter's CUDA PyTorch stack from `.venv` but
shadows e3nn locally. MACE jobs use a separate Python process and default to
`.venv-mace`; override that location with `MATSIM_MACE_VENV` at runtime.

---

## vLLM compatibility environment

Job scripts under `deployments/perlmutter/jobs/` (`job-llm-check-perlmutter.sh`,
`job-hypothesis-debate-perlmutter.sh`, `job-discovery-vllm-perlmutter.sh`,
`job-sequential-benchmark-perlmutter.sh`, `job-vllm-smoke-perlmutter.sh`) serve
local model checkpoints through `vllm serve` and talk to it over its
OpenAI-compatible `/v1` HTTP API.

### Why a separate venv

vLLM hard-pins `torch==2.13.0` and ships CUDA-version-specific compiled
kernels (FlashInfer, custom attention/sampling ops, etc.) built against that
exact torch build. `matsim-agents`/HydraGNN require `torch==2.14.0`, so the two
stacks cannot share one Python environment without either downgrading torch
(breaking HydraGNN) or risking ABI-mismatch crashes if vLLM's compiled
extensions are forced to run against a torch version they weren't built for.

This is not a problem in practice because vLLM only ever runs as a standalone
server process — matsim-agents code never imports `vllm` or `torch` from that
environment. It only needs the lightweight `openai` client package (already
installed in `.venv`, `.venv-uma`, and `.venv-mace`) to call the server's
`/v1` endpoint over HTTP. So vLLM is kept in its own isolated environment,
and nothing about `.venv`, `.venv-uma`, or `.venv-mace` needs to change.

### Installation

```bash
INSTALL_VLLM=1 bash deployments/perlmutter/setup/install.sh
```

This creates `$MATSIM_DIR/venv_vllm` and installs/import-checks `vllm` there.
Override the version with `VLLM_VERSION` (default `0.29.0`) and the install
location with `VLLM_VENV_PATH`.

### Running vLLM jobs

Job scripts default to `$MATSIM_DIR/venv_vllm` and invoke it directly:

```bash
$MATSIM_DIR/venv_vllm/bin/vllm serve <model_dir> --host 127.0.0.1 --port 8000 ...
```

### Multi-node vLLM serving (models too large for one node)

`deployments/perlmutter/jobs/job-serve-multinode-perlmutter.sh` serves a
single model across an `-N`-node Slurm allocation: it bootstraps a Ray
cluster over all allocated nodes (skipped for `-N 1`, where vLLM's native
multiprocessing TP is used instead) and runs `vllm serve` with
`--tensor-parallel-size = nodes * 4`. Requires `ray[default]` in `venv_vllm`
(installed automatically by `install-vllm-compat.sh`).

```bash
SERVE_MODEL_PATH=$MATSIM_DIR/../models/GLM-4.7 \
sbatch --nodes=4 deployments/perlmutter/jobs/job-serve-multinode-perlmutter.sh
```

`deployments/perlmutter/jobs/submit-all-model-debate-perlmutter.sh` submits
one such job per `open-model-catalog.json` entry, sized per model (see the
table in `job-serve-multinode-perlmutter.sh`'s header; ~25 nodes total if all
10 run concurrently). Prints the `export MATSIM_VLLM_*_BASE_URL=...` line to
run once each job's head-node IP is known, so
`benchmarks/portability/all_model_scientific_debate.py` can reach every
endpoint.

#### Known issues

- **`mistral-large-3` is skipped by default** by
  `submit-all-model-debate-perlmutter.sh` (pass `mistral-large-3` explicitly
  as an argument to force-include it). Its on-disk architecture is
  `PixtralForConditionalGeneration`, and vllm 0.29.0's bundled
  `vllm/model_executor/models/pixtral.py` imports `PixtralRotaryEmbedding`
  and `position_ids_in_meshgrid` from `transformers.models.pixtral.
  modeling_pixtral`. `venv_vllm`'s installed transformers (5.17.0, pulled in
  by vllm's unbounded `transformers>=5.10.4` pin) renamed the former to
  `PixtralVisionRotaryEmbedding` and removed the latter entirely, so the
  model fails to load. transformers 5.12.0 has both symbols, but
  downgrading it in the shared `venv_vllm` risks breaking the other,
  newer-architecture models (GLM MoE, DeepSeek V3.2, Kimi-K2.5, Qwen3 MoE)
  that may rely on newer transformers APIs — not attempted yet.
- **Gloo requires an exact `*_SOCKET_IFNAME` match, unlike NCCL.** NCCL
  tolerates `hsn` as a prefix match against Perlmutter's real interfaces
  (`hsn0`-`hsn3`), but Gloo (used for CPU-side bootstrap by Ray and even by
  vLLM's single-node multiprocessing executor) does not, and fails with
  `Unable to find address for: hsn` if `GLOO_SOCKET_IFNAME` is forced to the
  bare prefix. `job-serve-multinode-perlmutter.sh` leaves `GLOO_SOCKET_IFNAME`
  unset so Gloo auto-selects a real interface; only `NCCL_SOCKET_IFNAME` is
  overridden.

---

## VASP 6.6.1 GPU build (NVHPC OpenACC, multi-node enabled)

Three scripts together produce a multi-node-capable VASP 6.6.1 GPU binary on
Perlmutter A100 nodes (sm_80) and a runtime launcher consumed by
`matsim_agents.backends.dft.vasp_relax` via the `MATSIM_VASP_LAUNCHER` env var.

### Toolchain
- `PrgEnv-gnu/8.5.0` + `cpe/24.07` + `cray-mpich/8.1.30` (NVIDIA variant) +
  `cudatoolkit/12.9` + `cray-fftw/3.3.10.11` + `cray-libsci/25.09`
  (`libsci_nvidia_mp` for BLAS/LAPACK).
- Compilers: `nvfortran` / `nvc` / `nvc++` from NVHPC 25.5 SDK (PATH override;
  Cray `ftn`/`cc` wrappers are bypassed).
- VASP CPP defines: `-DACC_OFFLOAD -DNVCUDA -DUSENCCL` (NVHPC OpenACC offload).
- scaLAPACK: built locally from netlib 2.2.0 source against the same
  nvfortran + cray-mpich stack. The cray-libsci NVIDIA variant ships no
  scalapack, and the NVHPC-bundled `libscalapack.a` is linked against
  OpenMPI/HPC-X and is ABI-incompatible with cray-mpich.

### Critical compatibility notes
- For nvfortran the cray-mpich `mpi.mod` *must* come from
  `/opt/cray/pe/mpich/8.1.30/ofi/nvidia/23.3/include` — the `gnu/12.3` variant
  is GFortran-built and rejected by nvfortran (`Corrupt or Old Module file`).
  `build-vasp-gpu-perlmutter.sh` auto-detects and overrides `MPICH_DIR`.
- The scalapack build must define `CDEFS=-DAdd_` so the REDIST C wrappers emit
  Fortran-mangled symbols (`pzgemr2d_`, `pcgemr2d_`, `pdgemr2d_`,
  `psgemr2d_`, `pztrmr2d_`, `pdtrmr2d_`); without these VASP fails to link.
- The upstream scalapack Makefile races on `ar cr`, so the build must be
  serial (`make -j 1 lib`).

### Scripts

#### `build-scalapack-perlmutter.sh`
Builds netlib scaLAPACK 2.2.0 against the Perlmutter NVIDIA stack.

**What it does:**
1. Sources `perlmutter-module-stack.sh` and calls `load_perlmutter_modules_nvidia`.
2. Resolves `MPICH_DIR`, `LIBSCI_NVIDIA` (NVIDIA/.../x86_64), and `GTL_DIR`.
3. Writes a netlib-style `SLmake.inc` with `FC=nvfortran`, `CC=nvc`,
   `CDEFS=-DAdd_`, `BLASLIB=-L${LIBSCI_NVIDIA}/lib -lsci_nvidia_mp`.
4. Runs `make -j 1 lib` and installs `libscalapack.a` under `external/scalapack/install/lib/`.

**Usage:**
```bash
bash deployments/perlmutter/setup/build-scalapack-perlmutter.sh
# Output: external/scalapack/install/lib/libscalapack.a
```

#### `build-vasp-gpu-perlmutter.sh`
Prefers NERSC's own pre-built `vasp/6.6.1-gpu` module (see `VASP_FACILITY_MODULE`)
and exits immediately if it loads and passes a smoke test; otherwise builds
VASP 6.6.1 (`vasp_std`, `vasp_gam`, `vasp_ncl`) with the NVHPC OpenACC GPU
port. Source layout convention: `${REPO}/external/vasp6/src/vasp.6.6.1/...`.
Set `VASP_SKIP_FACILITY_MODULE=1` to always build from source.

**What it does:**
1. Loads the NVIDIA-variant module stack (matches the launcher).
2. Auto-builds scaLAPACK by invoking `build-scalapack-perlmutter.sh` if
   `${SCALAPACK_ROOT}/lib/libscalapack.a` is missing (set
   `SCALAPACK_AUTOBUILD=0` to skip; set `SCALAPACK_ROOT=""` to disable
   scalapack entirely and produce a single-node `-DnoSCALAPACK` build).
3. Generates `makefile.include` (controlled by `REGENERATE_MAKEFILE=1`) with
   `FC = nvfortran -mp -acc $(GPU)`, `LLIBS = $(MPI_LIB) -cudalib=cublas,cusolver,cufft,nccl -cuda`,
   `BLAS = -L${libsci_nvidia}/lib -lsci_nvidia_mp`, plus the resolved
   scalapack lib + `-DscaLAPACK` define.
4. Runs `make PREFIX=$PREFIX DEPS=1 MODS=1 -j$NCORES <target>` for each variant.

**Usage:**
```bash
# First-time / clean rebuild of all three variants
REGENERATE_MAKEFILE=1 CLEAN_BUILD=1 NCORES=16 \
  bash deployments/perlmutter/setup/build-vasp-gpu-perlmutter.sh

# Build only vasp_std
VASP_TARGET=std bash deployments/perlmutter/setup/build-vasp-gpu-perlmutter.sh

# Single-node build without scalapack (faster, no multi-node parallel diag)
SCALAPACK_ROOT="" REGENERATE_MAKEFILE=1 CLEAN_BUILD=1 \
  bash deployments/perlmutter/setup/build-vasp-gpu-perlmutter.sh
```

**Tunables:** `VASP_ROOT`, `PREFIX=build`, `NCORES`, `CLEAN_BUILD=0|1`,
`VASP_TARGET=all|std|gam|ncl`, `REGENERATE_MAKEFILE=0|1`, `GPU_ARCH=cc80`
(A100; use `cc90` for H100, `cc89` for L40), `CUDA_VER=12.9`,
`SCALAPACK_ROOT`, `SCALAPACK_AUTOBUILD=0|1`.

**Outputs:** `external/vasp6/src/vasp.6.6.1/bin/{vasp_std,vasp_gam,vasp_ncl}`.

**Long builds:** the full preprocess + compile + link pass takes ~25 min per
variant on a Perlmutter login node. Launch under `setsid nohup` so the build
survives login-node disconnects:
```bash
TS=$(date +%Y%m%d-%H%M%S)
LOG="external/vasp6/logs/build-${TS}.log"
REGENERATE_MAKEFILE=1 CLEAN_BUILD=1 NCORES=16 \
  setsid nohup bash deployments/perlmutter/setup/build-vasp-gpu-perlmutter.sh \
  > "$LOG" 2>&1 < /dev/null & disown
```

#### `run-vasp-gpu-perlmutter.sh`
Runtime `MATSIM_VASP_LAUNCHER`. Invoked from the cwd containing
`INCAR/POSCAR/KPOINTS/POTCAR`; no argv is passed. Sources the NVIDIA module
stack, exports `CUDA_HOME`/`LD_LIBRARY_PATH`/`MPICH_GPU_SUPPORT_ENABLED=1`,
and `srun`s the requested variant.

**Usage (in a Slurm allocation):**
```bash
export MATSIM_VASP_LAUNCHER=$PWD/deployments/perlmutter/launchers/run-vasp-gpu-perlmutter.sh
export VASP_VARIANT=std       # or gam / ncl
export NRANKS=4 OMP_NUM_THREADS=16 GPUS_PER_NODE=4
# ...then anything that calls matsim_agents.backends.dft.vasp_relax.run_vasp(...)
```

For multi-node runs increase `NRANKS` to `4 * <num_nodes>` and keep
`GPUS_PER_NODE=4`; the launcher inherits the Slurm allocation node count.

### End-to-end build + sanity check
```bash
# 1. Place the source tree (one-time)
mkdir -p external/vasp6/src external/vasp6/logs
tar -xzf vasp.6.6.1.tar.gz -C external/vasp6/src/

# 2. Build (auto-builds scalapack first time)
REGENERATE_MAKEFILE=1 CLEAN_BUILD=1 NCORES=16 \
  bash deployments/perlmutter/setup/build-vasp-gpu-perlmutter.sh \
  2>&1 | tee external/vasp6/logs/build-$(date +%F).log

# 3. Confirm scalapack REDIST symbols are linked in
nm external/vasp6/src/vasp.6.6.1/bin/vasp_std | grep -E 'pzgemr2d_|pdgemr2d_'

# 4. Smoke test in a 1-node allocation
salloc -N 1 -C gpu -q interactive -t 30 -A <allocation>
export MATSIM_VASP_LAUNCHER=$PWD/deployments/perlmutter/launchers/run-vasp-gpu-perlmutter.sh
cd <work_dir_with_INCAR_POSCAR_KPOINTS_POTCAR>
"$MATSIM_VASP_LAUNCHER"
```

---

## Requirements

### Quick Setup (`setup_matsim_perlmutter.sh`)
- Running on a Perlmutter login or compute node
- Existing matsim-owned environment at:
  ```
  $MATSIM_DIR/.venv
  ```

### Full installation (`install.sh`)
- Running on a Perlmutter login node (compute nodes work but slower)
- Sufficient disk space for conda environment (~10-20 GB)
- Internet access (for PyPI package downloads)
- ~30-45 minutes for first-time build

---

## Comparison: Quick Setup vs Fresh Installation

| Aspect | Quick Setup | Fresh Installation |
|--------|------------|-------------------|
| **Speed** | Minutes (1-2 min) | 30-45 minutes |
| **Disk Usage** | None beyond the installed environment | ~10-20 GB inside the checkout by default |
| **Isolation** | Reuses `.venv` | Matsim-owned; `VENV_PATH` is configurable |
| **Reproducibility** | Fast reuse | Rebuildable from script |
| **Best for** | Development, testing | Aligned install/runtime and rebuilds |
| **Env location** | `$MATSIM_DIR/.venv` | `$MATSIM_DIR/.venv` by default |

---

## Workflow Examples

### Development Workflow (Quick Setup)
```bash
# One-time setup
source deployments/perlmutter/setup/setup_matsim_perlmutter.sh --gpu

# Every session
cd matsim-agents
source deployments/perlmutter/setup/setup_matsim_perlmutter.sh --gpu
python -m matsim_agents ...
```

### Production Workflow (Fresh Installation)
```bash
# Initial setup (30-45 min, run once)
bash deployments/perlmutter/setup/install.sh

# Every session
source deployments/perlmutter/setup/setup_matsim_perlmutter.sh --gpu
python -m matsim_agents ...

# Rebuild and reinstall in a fresh environment
RECREATE_MACE_ENV=1 bash deployments/perlmutter/setup/install.sh
```

### SLURM Job Submission (Both Approaches)
```bash
#!/bin/bash
#SBATCH -N 1
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 1:00:00
#SBATCH -A <allocation>

# Load environment (choose one)

# Option 1: Quick setup (if the matsim environment exists)
source deployments/perlmutter/setup/setup_matsim_perlmutter.sh --gpu

# Option 2: Activate a custom env path used during install
# source /path/used/as/VENV_PATH/bin/activate

matsim-agents al run path/to/al_config.yaml
```

---

## Troubleshooting

### "module command not found"
You must be running on a Perlmutter login node. The module system is not available on external machines.

### "Python virtual environment not found" (Quick Setup)
Ensure the matsim-owned environment exists at:
```
$MATSIM_DIR/.venv
```

Contact the project maintainers if it needs to be re-created.

### "virtual environment not found" (Fresh Installation)
The environment was not created. Re-run the installation:
```bash
bash install.sh
```
Default expected path:
```
$MATSIM_DIR/.venv
```

### CUDA not available
- Ensure you're using GPU nodes (`-C gpu`)
- Load the GPU module stack through the quick-setup helper:
  ```bash
  source setup_matsim_perlmutter.sh --gpu
  ```

### PyTorch import fails
Check CUDA compatibility:
```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import torch; print(torch.__version__)"
```

### "hf command not found"
`install.sh` installs `huggingface_hub`, which provides `hf`.
If your environment predates that update, re-run:
```bash
bash install.sh
```

### Out of memory during build
If the installation fails with OOM:
```bash
# Reduce parallel jobs
MAX_JOBS=4 bash install.sh
```

### Install FairChem for UMA
Use the canonical opt-in so FairChem is installed and verified against the
shared dependency contract:
```bash
INSTALL_UMA=1 bash install.sh
```

---

## Perlmutter Specifics

### Compute Hardware
- **A100 GPUs:** Compute Capability SM80 (Ampere)
- **Node Configuration:** NVIDIA A100 with CPU support
- **CUDA Version:** 12.9 (matches PyTorch cu129 wheels)

### Important Environment Variables
- `TORCH_CUDA_ARCH_LIST`: Set to `8.0` (A100 compute capability)
- `MAX_JOBS`: Parallel build jobs (default: 16)
- `TORCH_CUDA_TAG`: PyTorch CUDA version tag (default: cu129)

### Module Stack Details
- **Cray Programming Environment:** cpe/24.07
- **PrgEnv-gnu/8.5.0:** GNU compiler suite
- **gcc-native/13.2:** Modern GCC for C++ extensions
- **cudatoolkit/12.9:** NVIDIA CUDA (matches PyTorch wheels)
- **Miniforge3:** Conda package manager

---

## Additional Resources

- [HydraGNN Repository](https://github.com/ORNL/HydraGNN)
- [matsim-agents Repository](https://github.com/ORNL/matsim-agents)
- [NERSC Perlmutter Documentation](https://docs.nersc.gov/systems/perlmutter/)
- [PyTorch CUDA Wheels](https://download.pytorch.org/whl/)
