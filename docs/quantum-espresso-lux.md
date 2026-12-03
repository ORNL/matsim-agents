# Quantum ESPRESSO on Lux (AMD MI355X, gfx950)

This page documents how matsim-agents builds and runs Quantum ESPRESSO (QE)
`pw.x` with AMD GPU offload on OLCF Lux. Lux uses AMD MI355X GPUs (target
architecture `gfx950`) and does not provide the Cray programming environment;
do not reuse Frontier's `gfx90a` build flags or binaries. Source code, build
tree, and install prefix live under `external/quantum-espresso/lux/`
(gitignored). The recipe itself is committed under `deployments/lux/setup/`
and `deployments/lux/launchers/`.

## Status and support boundary

`pw.x` built with this recipe runs its plane-wave SCF on the GPUs: `rocprofv3`
records OpenMP target, rocBLAS, and rocFFT kernel dispatches on every MPI rank,
on one and two nodes, and energies, forces, and stress agree with a CPU build
(see [Validation](#validation)). The following limits apply:

- Only `pw.x` is built and validated. Other QE executables are not supported.
- Validation covers norm-conserving silicon SCF with forces and stress, using
  the Davidson solver and k-point (not gamma-only) FFTs. Ultrasoft/PAW,
  spin/noncollinear, DFT+U, hybrid functionals, task groups, and other solvers
  are untested.
- GPU performance is not qualified. The 64-atom validation case is slower on
  one GPU (8.9 s) than on eight CPU ranks (4.1 s); larger systems were not
  benchmarked.
- GPU-aware MPI and batched FFTs are disabled. Use k-point pools to spread work
  over GPUs (see [Run](#run)).
- There is no matsim-agents runtime integration (active-learning DFT step) for
  Lux yet.

Lux's user guide says MPI is not officially verified and recommends limiting
MPI workloads to 16 nodes. Consult the
[OLCF Lux User Guide](https://docs.olcf.ornl.gov/systems/lux_user_guide.html)
for current module compatibility and scheduler policy; inspect module
availability with `module spider` rather than assuming the defaults below
remain installed.

## What gets built

- QE `develop_omp5` branch at commit
  `50d1c488aa070cfcf3a3b27b74853626837c0adf` (full clone, with the `devxlib`,
  `mbd`, and `wannier90` submodules). This branch carries the OpenMP target
  implementation of PW. QE's `develop` branch builds with GPU flags on Lux but
  contains no PW target regions, so it runs entirely on the CPU.
- GPU offload via OpenMP target (`QE_ENABLE_OFFLOAD`) with rocBLAS and
  hipFFT/rocFFT (`QE_ENABLE_ROCM`), targeting `gfx950`.
- `pw.x` only.

## Toolchain (pinned)

| Component | Version | Purpose |
|---|---|---|
| `rocm` | 7.2.4 | AMD GPU runtime, rocBLAS, hipFFT; override with `ROCM_MODULE` |
| `amd-llvm` | 7.2.4 | `amdclang`, `amdclang++`, `amdflang` (LLVM Flang 22); override with `AMD_LLVM_MODULE` |
| `openmpi` | 5.0.10 | MPI; override with `MPI_MODULE` |
| `amdfftw` | 5.3 | host FFTW; override with `FFTW_MODULE` |
| `amdblis`, `amdlibflame` | 5.3 | AOCL BLAS/LAPACK; override with `AMDBLIS_MODULE`, `AMDLIBFLAME_MODULE` |

The script uses `cmake` (3.27 or newer, for AOCL support) and `git` from the
current environment; set `CMAKE_MODULE` and `GIT_MODULE` if they must be
loaded.

## Build

Lux compute nodes have no network access. Fetch and patch the sources on a
login node, then build on a login node with modest parallelism or on a compute
node. From the matsim-agents root:

```bash
# Login node: clone QE, fetch submodules, apply the Lux patch.
PREPARE_ONLY=1 bash deployments/lux/setup/build-qe-gpu-lux.sh

# Login node, or inside a compute-node allocation:
NCORES=16 bash deployments/lux/setup/build-qe-gpu-lux.sh
```

Compilation cross-targets the GPU and does not need a GPU allocation. The
build takes about five minutes with 16 processes.

### Layout (defaults)

```text
external/quantum-espresso/lux/
├── src/                  # QE develop_omp5 at the pinned commit, patched
├── build-gpu/            # CMake build tree, cmake.log, build.log
├── install-gpu/bin/pw.x
└── qe-build-record.txt   # commit, patch hash, modules, executable hash
```

Useful overrides:

```bash
QE_PREFIX=/path/to/qe-lux bash deployments/lux/setup/build-qe-gpu-lux.sh
CLEAN_BUILD=0 bash deployments/lux/setup/build-qe-gpu-lux.sh   # reuse build-gpu/
EXTRA_CMAKE_ARGS="-DSOME_OPTION=ON" bash deployments/lux/setup/build-qe-gpu-lux.sh
```

`QE_COMMIT` and `QE_PATCH` select another revision and patch; the patch is
written against the pinned commit and other revisions are untested.

### Workarounds baked into the build script

`develop_omp5` was developed against the Cray compiler and its HIP-based
OpenMP runtime. The script applies
[`patches/qe-develop-omp5-lux-amdflang.patch`](../deployments/lux/setup/patches/qe-develop-omp5-lux-amdflang.patch)
and sets compiler flags for the differences in AMD LLVM Flang and its OpenMP
runtime:

- **Offload flags on every library with target code.** The branch's CMake
  compiles `upflib` and the dense, ParO, and RMM solver libraries without
  OpenMP, silently dropping their `target data` mappings, so later rocBLAS
  calls receive unmapped (null) device pointers. The patch links
  `qe_openmp_fortran` into them and scopes `--offload-arch` to that target.
- **Synchronization after HIP library calls.** rocBLAS and hipFFT kernels are
  asynchronous, and LLVM's OpenMP runtime does not share HIP's stream, so
  OpenMP could read results before they were written (subspace matrices read
  back as zero). The patch calls `hipDeviceSynchronize` after each rocBLAS call
  and after unstreamed 1D/2D hipFFT executions. A failed rocBLAS call is now
  fatal instead of a warning.
- **`-fno-version-loops-for-stride` (placed after `-O3`).** Flang's loop
  versioning duplicates target regions on the host but not in the device
  image, causing `Failed to load kernel` at startup.
- **Nested reduction in `MYDDOT_VECTOR_GPU`.** Flang 22 returns 0 for a
  `parallel do simd reduction` nested in a `declare target` function, giving
  NaN wavefunctions in Davidson; under `__flang__` the patch uses
  `simd reduction`.
- **`-fcomplex-arithmetic=improved` for the Davidson library.** Avoids a
  runtime complex-division call (`__divdc3`) that is unavailable on the device.
- **`pw.x` link line.** Listing `qe_modules`, `qe_lax`, and `qe_upflib` again
  on `qe_pw_exe` duplicates device symbols in LLVM offload linking; the patch
  links `qe_pw` only. `-Wl,-z,execstack` is required by AMD Flang.
- **C interoperability fixes** required by Flang in the hipFFT and rocBLAS
  interfaces (`TARGET` attributes, `c_associated`, `INTEGER(C_INT)`
  dimensions), and removal of a nonconforming pinned-memory allocator for the
  FFT buffers.

The patch also touches the batched-FFT scatter routines and the task-group
gather so that they compile; those code paths are not enabled or validated.

## Run

```bash
export PROJECT_ROOT=$PWD                     # matsim-agents root
cd /path/to/run-directory                    # input and pseudopotentials

# Two nodes, one GPU and one MPI rank per node, one k-point pool per GPU:
sbatch -A <account> -N 2 \
  "$PROJECT_ROOT/deployments/lux/launchers/run-pw-gpu-lux.sh" pw.in -nk 2

# Or inside an existing allocation:
bash "$PROJECT_ROOT/deployments/lux/launchers/run-pw-gpu-lux.sh" pw.in -nk 2
```

The launcher loads the build's modules, runs one MPI rank per GPU
(`-N`/`--gpus-per-node` set the count), and defaults to `OMP_NUM_THREADS=1` and
`OMP_TARGET_OFFLOAD=MANDATORY`. Arguments after the input file are passed to
`pw.x`.

Distribute work over GPUs with k-point pools (`-nk <ranks>`, at most the number
of k-points). Without pools, ranks share the plane-wave/FFT grid and every FFT
moves data between device and host for MPI: the 64-atom, one-k-point case took
101 s on two nodes with one GPU each (job 456145), against 9 s on a single GPU.

## Verifying GPU execution

`OMP_TARGET_OFFLOAD=MANDATORY` and a GPU allocation do not show that a program
used the GPU: a binary without target regions passes both. Set
`QE_GPU_TRACE=1` to run every rank under `rocprofv3`; the launcher then prints
the GPU kernel dispatches per rank and fails unless each rank dispatched OpenMP
target kernels:

```bash
QE_GPU_TRACE=1 sbatch -A <account> -N 2 \
  "$PROJECT_ROOT/deployments/lux/launchers/run-pw-gpu-lux.sh" pw.in -nk 2
```

```text
GPU kernel dispatches per MPI rank (.../qe-gpu-trace-456140):
  rank-0-lux146: 162933 total, 89827 OpenMP target
  rank-1-lux148: 81078 total, 44754 OpenMP target
All 2 ranks ran OpenMP target kernels on a GPU.
```

Traces (`trace_kernel_trace.csv`, `trace_memory_copy_trace.csv`) are written
to `qe-gpu-trace-<jobid>/rank-<n>-<host>/`. Tracing adds overhead; leave it
off for production runs.

## Validation

All runs used the recipe-built `pw.x` or a binary built from the same patched
source, the `Si.pz-vbc.UPF` pseudopotential from QE's test suite, one OpenMP
thread per rank, and `OMP_TARGET_OFFLOAD=MANDATORY`.

| Case | Layout | Result |
|---|---|---|
| Si₂ SCF (`test-suite/pw_scf/scf.in`) | 2 nodes × 1 GPU, `-nk 2` (job 456139) | −15.79449443 Ry (QE benchmark −15.79449593 Ry at `conv_thr` 1e-6); 1139 and 1021 GPU kernel dispatches |
| Si₂ SCF | 1 node × 2 GPUs, `-nk 2` (job 456141) | −15.79449443 Ry; ranks on distinct GPUs |
| Si₂, displaced atom, `conv_thr` 1e-11 | 1 GPU; 2 ranks without pools | Energy −15.78841763 Ry, force, and stress equal to a CPU build with the same rank count to all printed digits |
| Si₆₄ SCF, 1 k-point | 1 GPU; 2 nodes × 1 GPU without pools (job 456145) | −506.72926206 Ry, equal to an 8-rank CPU build |
| Si₆₄ SCF, 3 k-points | 2 nodes × 1 GPU, `-nk 2` (job 456140) | −506.92071160 Ry, equal to a 1-GPU run; 162,933 and 81,078 GPU kernel dispatches; sampled GPU utilization up to 50% |

The CPU reference was QE `develop` (commit `8aae2d90`) built with the same
toolchain; profiling confirmed it dispatched no GPU kernels.

## Module-stack isolation from matsim-agents Python

Do not mix this QE toolchain with the matsim-agents Python/ML environment in
the same shell. The launcher resets and reloads modules; couple QE jobs to
other workflow steps through files until a Lux runtime path is integrated.

## References

- [OLCF Lux User Guide](https://docs.olcf.ornl.gov/systems/lux_user_guide.html)
- [Quantum ESPRESSO documentation](https://www.quantum-espresso.org/documentation/)
- [HPC platform status](hpc-platforms.md)
