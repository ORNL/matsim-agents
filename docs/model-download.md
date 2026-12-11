# Downloading LLM model weights for vLLM

The vLLM backend requires the model weights to be present on local (or
parallel) filesystem before starting the server. This page covers the
recommended model (`Qwen/Qwen2.5-72B-Instruct`) and the download
procedure on a workstation and on Frontier (OLCF).

---

## Prerequisites

`huggingface_hub >= 1.12` is already installed into the matsim-agents
environment (it is a transitive dependency). Starting from version 1.12
the `huggingface-cli` command was renamed to `hf`.

Verify your installation:
```bash
hf --version        # should print 1.12.x or newer
```

If it is missing or too old, install/upgrade it:
```bash
pip install -U "huggingface_hub"
```

> **Note**: if you see `huggingface-cli: error: invalid choice: 'download'`
> your installed version is ≤ 0.4.x (e.g. a system or user-local install
> that predates the conda env). Always use the `hf` binary from inside the
> activated conda/virtual environment.

---

## Recommended model

| Model | HuggingFace ID | Size | Notes |
|---|---|---|---|
| Qwen 2.5 72B Instruct | `Qwen/Qwen2.5-72B-Instruct` | ~150 GB (37 safetensor shards) | Default for matsim-agents on HPC. Requires ≥2 AMD MI250X GPUs with vLLM. |
| Qwen 2.5 14B Instruct | `Qwen/Qwen2.5-14B-Instruct` | ~28 GB | Fits on a single GPU; suitable for testing. |

---

## Workstation (interactive, foreground)

```bash
# Activate the matsim-agents env first
source .venv/bin/activate   # or: conda activate <env>

mkdir -p /path/to/models
hf download Qwen/Qwen2.5-72B-Instruct \
    --local-dir /path/to/models/Qwen2.5-72B-Instruct
```

The download is **resumable**: if interrupted, re-run the same command
and `hf` will skip already-complete shards.

---

## Frontier (OLCF) — background download from a login node

Frontier login nodes have outbound internet access but interactive
sessions time out. Use `nohup` to keep the download running in the
background.

### Step 1 — load miniforge and the matsim-agents conda env

```bash
ml miniforge3/23.11.0-0
```

### Step 2 — start the download as a background job

Use `conda run` to invoke `hf` inside the environment without needing
to activate it (activation in subshells can fail on Frontier because
`module` commands are not available there):

```bash
VENV=/lustre/orion/<project>/proj-shared/matsim-agents/.venv
MODEL_DIR=/lustre/orion/<project>/proj-shared/models/Qwen2.5-72B-Instruct
LOG=/lustre/orion/<project>/proj-shared/models/qwen_download.log

mkdir -p "$MODEL_DIR"
nohup conda run -p "$VENV" hf download Qwen/Qwen2.5-72B-Instruct \
    --local-dir "$MODEL_DIR" \
    > "$LOG" 2>&1 &

echo "Download PID: $!"
```

> **Why `conda run -p <venv>` instead of activating?**  
> `source activate` and `conda activate` both rely on shell functions
> that are set up by `conda init`. On Frontier login nodes these
> functions are available in interactive shells, but not in subshells
> created by `nohup &`. `conda run -p <path>` side-steps this by
> running the command directly inside the environment's prefix without
> modifying the calling shell.

### Step 3 — monitor progress

```bash
# Disk usage (grows as shards arrive — expect ~150 GB total)
du -sh "$MODEL_DIR"

# Number of completed .safetensors shards (37 when done)
ls "$MODEL_DIR"/*.safetensors 2>/dev/null | wc -l

# Last lines of the log (shows "✓ Downloaded" when complete)
tail -5 "$LOG"

# Confirm the process is still running
ps -p <PID>
```

### Step 4 — verify completion

When finished the log ends with:
```
✓ Downloaded
  path: /lustre/orion/<project>/proj-shared/models/Qwen2.5-72B-Instruct
```
And the directory contains 37 `.safetensors` files (~133 GB on disk after
deduplication of HuggingFace cache blobs).

---

## Downloading other models

Replace `Qwen/Qwen2.5-72B-Instruct` with any public HuggingFace model ID:

```bash
nohup conda run -p "$VENV" hf download \
    meta-llama/Llama-3.1-8B-Instruct \
    --local-dir /lustre/orion/<project>/proj-shared/models/Llama-3.1-8B-Instruct \
    > /lustre/orion/<project>/proj-shared/models/llama_download.log 2>&1 &
```

For **gated models** (e.g. Llama 3 family) you must first accept the
license on HuggingFace and log in:
```bash
conda run -p "$VENV" hf auth login
# enter your HuggingFace token when prompted
```

---

## Starting the vLLM server

Once the weights are downloaded, start the server in a compute job or
interactive allocation. Example for Frontier (single node, 8 GPUs):

```bash
#!/bin/bash
#SBATCH -N 1 -t 02:00:00 -A <project> -p batch

module reset
ml rocm/7.2.0 amd-mixed/7.2.0 PrgEnv-gnu miniforge3/23.11.0-0
module unload darshan-runtime
conda activate /lustre/orion/<project>/proj-shared/matsim-agents/.venv

pip install vllm  # if not already installed

vllm serve Qwen/Qwen2.5-72B-Instruct \
    --model /lustre/orion/<project>/proj-shared/models/Qwen2.5-72B-Instruct \
    --tensor-parallel-size 8 \
    --port 8000 \
    --host 0.0.0.0
```

Then point matsim-agents at it:
```bash
export MATSIM_LLM_PROVIDER=vllm
export MATSIM_VLLM_BASE_URL=http://<compute-node-hostname>:8000/v1
export MATSIM_LLM_MODEL=Qwen/Qwen2.5-72B-Instruct
matsim-agents chat ...
```

---

## Lux (OLCF) — open models from a login node

Lux compute nodes have no outbound network, so the downloaders run on a login node (not via
`sbatch`). They use the `hf` CLI from the Lux `.venv` and write to `$PROJ/models/<name>`:

```bash
# Open-access set
nohup bash deployments/lux/download/download-open-models-lux.sh > dl-open-models.log 2>&1 &

# Open set plus gated Llama and Muse Spark Open models (run `.venv/bin/hf auth login` first)
nohup bash deployments/lux/download/download-models-lux.sh > dl-models.log 2>&1 &

# Subset
MODEL_IDS="Qwen/Qwen2.5-14B-Instruct" bash deployments/lux/download/download-open-models-lux.sh
```

Serving is described in [hpc-platforms.md](hpc-platforms.md) (vLLM inference serving, Lux).

## Perlmutter (NERSC) — open LLM benchmark models

The sequential benchmark job reads weights directly from CFS. Download them
once from a login node using the catalog-driven batch script:

```bash
# All open-catalog models (~718 GB total)
sbatch deployments/perlmutter/download/download-open-models-perlmutter.sh

# Subset only
MODEL_IDS="Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-72B-Instruct" \
  sbatch deployments/perlmutter/download/download-open-models-perlmutter.sh
```

Weights land at `$PROJ/models/<local_dir>/` and stay there permanently.
The benchmark job (`job-sequential-benchmark-perlmutter.sh`) reads them
directly from CFS — nothing is staged to scratch or tmpfs.

> **CFS flock note**: downloads run on login or shared-CPU nodes where CFS
> locking works fine. It is only compute-node vLLM startup that must not
> touch CFS for locking; the benchmark job handles this automatically by
> redirecting all JIT caches to node-local `/tmp`.

Monitor progress:
```bash
squeue -u $USER
tail -f $PROJ/runs/download-open-<jobid>.log 2>/dev/null
```

---

## UMA MLIP weights on Perlmutter (prefetch **required**)

The active-learning and warm-start jobs use the UMA foundation MLIP
(`facebook/UMA`, e.g. `uma-s-1p1`) via `fairchem-core`. On Perlmutter these
weights **must be pre-fetched before running any compute job** — a compute
job will *not* download them itself. There are two independent reasons:

1. **No outbound internet on compute nodes.** Perlmutter compute nodes cannot
   reach `huggingface.co`, so a lazy first-use download is impossible there.
2. **CFS does not support file locking on compute nodes.** The project
   filesystem (CFS, `/global/cfs/...`) is mounted over DVS on compute nodes,
   which does not implement `fcntl.flock`. `huggingface_hub` takes a per-file
   lock while writing to its cache, so a download that targets CFS from a
   compute node fails immediately with `OSError: [Errno 524] Unknown error 524`.

Because of this, the download job streams each checkpoint and reference file
directly into a self-contained bundle on non-purgeable project storage. Compute
jobs load those local files directly and never invoke Hugging Face cache logic.

> **Caveat — the bundle must be installed first.** If a model bundle is absent,
> the job fails fast with its expected project-storage path. Run the download
> step below once per model before submitting AL or warm-start jobs.

### Step 0 — one-time Hugging Face auth (gated repo)

`facebook/UMA` is gated. Accept the license at
<https://huggingface.co/facebook/UMA>, then log in once on a login node:
```bash
source $REPO/.venv-uma/bin/activate
hf auth login          # paste your hf_... token; writes ~/.cache/huggingface/token
hf auth whoami         # should print your username
```

### Step 1 — prefetch the weights (CPU job)

```bash
sbatch deployments/perlmutter/download/download-uma-perlmutter.sh
# multiple / alternate models:
UMA_MODELS="uma-s-1p1 uma-m-1p1" sbatch deployments/perlmutter/download/download-uma-perlmutter.sh
```

The download job bypasses `huggingface_hub` cache locking and writes each file
atomically into `$PROJ/models/artifacts/uma/<model>/`. No scratch or node-local
staging directory is used.

### Step 2 — verify the bundle

```bash
ls $PROJ/models/artifacts/uma/uma-s-1p1
# checkpoint.pt  atom_refs.yaml  form_elem_refs.yaml  manifest.json
```

### Step 3 — run compute jobs (offline reads)

The following jobs set `MATSIM_UMA_ARTIFACT_DIR` and load the bundle without any
download, cache lookup, or lock:

- `deployments/perlmutter/jobs/job-active-learning-paper-cases-perlmutter.sh`
- `deployments/perlmutter/jobs/job-uma-warmstart-perlmutter.sh`
- `deployments/perlmutter/jobs/job-uma-vasp-warmstart-perlmutter.sh`

Override `MATSIM_MODEL_ARTIFACTS_ROOT` to use another non-purgeable project path.
