# Lux QE GPU validation harness

The scripts and inputs that validated the GPU and CPU builds from `deployments/lux/setup/build-qe-gpu-lux.sh`
(QE `develop_omp5` @ `50d1c488` + `qe-develop-omp5-lux-amdflang.patch` `56e1d619…` +
`qe-lux-gpu-port.patch` `47ac73d3…` + `wannier90-lux-amdflang.patch` `4d5c75c6…`). Results are in
`docs/quantum-espresso-lux.md`.

`harness/` holds the scripts as they ran on Lux, so their absolute paths and output locations are
Lux paths. `install.sh` copies them into a root directory with the layout they expect and rewrites those paths.

## Contents

| Path | What |
|---|---|
| `install.sh` | Lays out `<root>/{feature-tests,smoke-test,pslibrary,src,release}`, fetches the pseudopotentials and checks their SHA-256 |
| `pseudo-manifest.txt` | 77 pseudopotentials: SHA-256, name and source. `qe-src` = QE's `pseudo/`, `qe-site` = pseudopotentials.quantum-espresso.org, `pslibrary` = pslibrary 1.0.0 (W-alloy benchmark, also on the QE site) |
| `smoke-test/` | Si2 and Si64 SCF inputs and `Si.pz-vbc.UPF` |
| `harness/*-tests.txt` | Test lists. Each line is `<test-suite dir> <input>`, or `<suite> <code> <program> <input>` for chains |
| `harness/pp-suites/` | pw → pp/dos/projwfc/bands chains (written by `make-pp-suites.py`) |
| `harness/*.in` | NEB and hybrid-functional inputs that are not part of QE's test-suite |

The QE test-suite inputs and benchmark outputs come from the QE source tree (`<root>/src/test-suite`).

## Running it

1. Build both flavors with the recipe. A different prefix for each is enough:
   ```bash
   PREPARE_ONLY=1 QE_PREFIX=$P bash deployments/lux/setup/build-qe-gpu-lux.sh        # login node
   QE_PREFIX=$P bash deployments/lux/setup/build-qe-gpu-lux.sh                       # compute node
   PREPARE_ONLY=1 QE_PREFIX=$P bash deployments/lux/setup/build-qe-cpu-lux.sh
   QE_CPU_OPENMP=0 QE_CPU_SCALAPACK=0 QE_PREFIX=$P bash deployments/lux/setup/build-qe-cpu-lux.sh
   ```
   The CPU references were made with the MPI-only CPU build (`QE_CPU_OPENMP=0 QE_CPU_SCALAPACK=0`);
   the recipe's default CPU build adds OpenMP and ScaLAPACK.
2. Install the harness. Run this on a login node, which has network access:
   ```bash
   QE_SRC=$P/src QE_GPU_BIN=$P/install-gpu/bin QE_CPU_BIN=$P/install-cpu/bin QE_MODULEFILES=$P/modulefiles \
   SLURM_ACCOUNT=<account> bash deployments/lux/validation/install.sh <root>
   ```
   The scripts call the executables as `<root>/release/develop_omp5-{gpu,cpu}-47ac73d3/bin`. The install links those paths to the given bin directories.
3. Create the CPU references once. These take a few hours:
   ```bash
   sbatch <root>/feature-tests/cpu-references.sh
   ```
4. Run the GPU validation jobs, each one Lux node:

   | Script | Checks |
   |---|---|
   | `module-check.sh` | Si2 SCF through the recipe's modulefiles (`<root>/modulefiles`) |
   | `gport-pw.sh` | 70 pw.x test-suite inputs and 10 restart chains vs the CPU build and QE benchmarks → `comparison-gport.txt` |
   | `gport-ph.sh` | 35 pw.x → ph.x phonon steps → `comparison-ph-gport.txt` |
   | `gport-chains.sh` | hp.x suites, DFT+U phonons, pp/dos/projwfc/bands chains, phonon tools, pw_lda+U on 2 ranks (with and without `-nk 2`) |
   | `gport-neb.sh` | neb.x examples, Si vacancy, k-points, 2 GPU images, silicon checks, 2 k-point pools |
   | `diag-exit1.sh` | Converged Si-vacancy NEB (`nstep_path` 60) and HSE without stress, on the GPU and CPU builds |
   | `gpsi-fix.sh` | The 12 inputs of the g_psi npol=2 fix. Use `SKIP_BUILD=1 GPU_PW=<root>/release/develop_omp5-gpu-47ac73d3/bin/pw.x` |
   | `perf-walloy128.sh` | W-alloy 128-atom performance benchmark (`deployments/lux/benchmarks/qe-walloy128-pw.in`, 8 GPUs) |
   | `perf-walloy128-cpu.sh` | The same input on all 128 cores with the default CPU build (OpenMP + ScaLAPACK), as 128×1, 64×2 and 32×4 ranks × threads. Builds it first unless `SKIP_BUILD=1` |
   | `perf-walloy128-bands.sh` | The same input: converged SCF and a 21-k-point band run on 8 GPUs, then `bands.x` with `lsym=.true.` (1 GPU, 1 and 16 CPU ranks) and `lsym=.false.` (1 and 16 CPU ranks); all band files must agree |
   | `cpu-thread-level-check.sh` | Si64 on 128 ranks with the CPU build, with and without ScaLAPACK, at `MPI_THREAD_MULTIPLE` (ScaLAPACK runs abort in `MPI_Finalize`) and with the modulefile's `OMPI_MPI_THREAD_LEVEL=serialized` (all exit 0) |
   | `clean-recipe-check.sh` | Builds pw/neb/ph with the recipe from scratch and runs a smoke test of each |

   Results go to `<root>/feature-tests/runs/` and to `comparison-*.txt` and `*-<jobid>.out` next to the scripts.

`run-one.sh`, `run-tests.sh`, `run-ph.sh`, `run-chain.sh`, `run-neb.sh`, `hub-dev-run.sh`, `pools-check.sh`
and `silicon-check.sh` are the drivers the jobs above call. `compare*.py` and `hub-dev-compare.py` apply
the tolerances.
