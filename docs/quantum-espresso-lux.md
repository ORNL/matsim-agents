# Quantum ESPRESSO on Lux (AMD MI355X, gfx950)

This page documents how matsim-agents builds and runs Quantum ESPRESSO (QE)
`pw.x`, `neb.x`, and `ph.x` with AMD GPU offload on OLCF Lux. Lux uses AMD
MI355X GPUs (target architecture `gfx950`) and does not provide the Cray
programming environment; do not reuse Frontier's `gfx90a` build flags or
binaries. Source code, build tree, and install prefix live under
`external/quantum-espresso/lux/` (gitignored). The recipe itself is committed
under `deployments/lux/setup/` and `deployments/lux/launchers/`.

## Status and support boundary

`pw.x`, `neb.x`, and `ph.x` built with this recipe run on the GPUs:
`rocprofv3` records OpenMP target, rocBLAS, and rocFFT kernel dispatches on
every MPI rank, on one and two nodes, and SCF energies, forces, stress, NEB
barriers, and phonon frequencies agree with a CPU build of the same source
(see [Validation](#validation)). The following limits apply:

- Only `pw.x`, `neb.x`, and `ph.x` are built. Other QE executables are not
  supported.
- **Validate new feature combinations against a CPU build.** QE's OpenMP GPU
  branch was written for the Cray compiler. With AMD Flang, several defects
  gave wrong results or aborts rather than build errors (see
  [Workarounds](#workarounds-baked-into-the-build-script)); one changed a
  converged total energy by 0.5 Ry with no warning. They were found only by
  comparing with a CPU build, and code paths outside the validated set may
  hold more.
- Validated: silicon SCF with forces and stress; 70 `pw.x` inputs from QE's
  test suite covering ultrasoft and PAW pseudopotentials, collinear spin,
  noncollinear magnetism and spin-orbit, DFT+U and DFT+U+V, and hybrid
  functionals; NEB for molecular and solid-state paths; phonons at Γ and
  finite q, electron-phonon coupling, and DFT+U phonons from 11 of QE's
  phonon test suites. Every LDA and GGA functional in QE's internal library
  gives the same values on host and device.
- Not tested: meta-GGA, van der Waals functionals, libxc, real-space
  projectors, task groups, molecular dynamics, the other `pw.x` test-suite
  directories, NEB with FCP or GC-SCF, and the phonon suites for AHC,
  restart, multipoles, two-chemical-potential, and electron-phonon
  interpolation.
- GPU performance is not qualified. On the small validation inputs the GPU is
  no faster than a CPU: the 64-atom silicon SCF takes 6.7 s on one GPU and
  4.1 s on eight CPU ranks, the 70 `pw.x` test inputs take 729 s on one GPU
  and 683 s on one CPU core, the phonon inputs take about four times longer on
  one GPU than on four CPU ranks, and QE's NEB examples take 20–24 s on one
  GPU and 5–7 s on one CPU core. Larger systems were not benchmarked.
- GPU-aware MPI and batched FFTs are disabled. Spread work over GPUs with
  k-point pools or NEB images (see [Run](#run)).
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
- `pw.x`, `neb.x`, and `ph.x`. The GPU port covers the plane-wave SCF engine;
  `neb.x` and `ph.x` use it through `pw.x`'s routines, and `ph.x` adds
  offloaded application of the Hamiltonian in its linear-response solver.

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

Compilation cross-targets the GPU and does not need a GPU allocation. A clean
build takes about seven minutes with 16 processes and reproduces the validated
executables bit for bit (job 456781).

### Layout (defaults)

```text
external/quantum-espresso/lux/
├── src/                  # QE develop_omp5 at the pinned commit, patched
├── build-gpu/            # CMake build tree, cmake.log, build.log
├── install-gpu/bin/      # pw.x, neb.x, ph.x
└── qe-build-record.txt   # commit, patch hash, modules, executable hashes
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
runtime.

Build and link:

- **Offload flags on every library with target code.** The branch's CMake
  compiles `upflib` and the dense, ParO, and RMM solver libraries without
  OpenMP, silently dropping their `target data` mappings, so later rocBLAS
  calls receive unmapped (null) device pointers. The patch links
  `qe_openmp_fortran` into them and scopes `--offload-arch` to that target.
- **`-fno-version-loops-for-stride` (placed after `-O3`).** Flang's loop
  versioning duplicates target regions on the host but not in the device
  image, causing `Failed to load kernel` at startup.
- **`-fcomplex-arithmetic=improved` for the Davidson library.** Avoids a
  runtime complex-division call (`__divdc3`) that is unavailable on the device.
- **Executable link lines.** Listing `qe_modules`, `qe_lax`, and `qe_upflib`
  again on an executable duplicates device symbols in LLVM offload linking;
  the patch links `pw.x`, `neb.x`, and `ph.x` through their own library only.
  `-Wl,-z,execstack` is required by AMD Flang.
- **C interoperability fixes** required by Flang in the hipFFT and rocBLAS
  interfaces (`TARGET` attributes, `c_associated`, `INTEGER(C_INT)`
  dimensions), and removal of a nonconforming pinned-memory allocator for the
  FFT buffers.

Wrong results or aborts at run time:

- **Synchronization after HIP library calls.** rocBLAS and hipFFT kernels are
  asynchronous, and LLVM's OpenMP runtime does not share HIP's stream, so
  OpenMP could read results before they were written (subspace matrices read
  back as zero). The patch calls `hipDeviceSynchronize` after each rocBLAS call
  and after unstreamed 1D/2D hipFFT executions. A failed rocBLAS call is now
  fatal instead of a warning.
- **Nested reduction in `MYDDOT_VECTOR_GPU`.** Flang 22 returns 0 for a
  `parallel do simd reduction` nested in a `declare target` function, giving
  NaN wavefunctions in Davidson; under `__flang__` the patch uses
  `simd reduction`.
- **Spin-polarized PBEsol correlation.** With the PBE and PBEsol calls to
  `pbec_spin` as separate `CASE`s of one target region, Flang 22 at `-O2` and
  above evaluates both with the PBE parameter. Spin-polarized PBEsol runs
  converged normally to a total energy 0.52 Ry away from the CPU build (NiO).
  The patch uses a single call site.
- **Gamma-point FFT index arrays.** Flang maps two allocatable components of
  one derived-type variable used in the same target region as a single struct
  range, which conflicts with their separate mappings (`explicit extension not
  allowed`), aborting every gamma-point run. The gamma-point routines that use
  both `desc%nl` and `desc%nlm` now go through pointer aliases.
- **Pseudopotentials with only s projectors.** `ylmr2_omp` filled the l = 0
  spherical harmonic on the host while its caller reads it on the device, so
  systems such as hydrogen-only cells stopped with `charge is wrong`. The
  patch fills it on the device.
- **`neb.x` rocBLAS handle.** `pw.x` creates the rocBLAS handle in
  `run_pwscf`, which `neb.x` does not call; the patch creates it in `neb.x`.
- **`neb.x` with images (`-ni`).** Every image's lead rank read the path
  namelist from a unit that only the first rank had opened, which aborts in
  Flang's runtime; the patch reads it on the first rank only.

The patch also touches the batched-FFT scatter routines and the task-group
gather so that they compile; those code paths are not enabled or validated.

## Run

```bash
export PROJECT_ROOT=$PWD                     # matsim-agents root
cd /path/to/run-directory                    # input and pseudopotentials
LAUNCHER="$PROJECT_ROOT/deployments/lux/launchers/run-pw-gpu-lux.sh"

# pw.x: two nodes, one GPU and one MPI rank per node, one k-point pool per GPU.
sbatch -A <account> -N 2 "$LAUNCHER" pw.in -nk 2

# neb.x: two GPUs on one node, one NEB image per GPU at a time.
QE_EXE=neb.x sbatch -A <account> --gpus-per-node=2 "$LAUNCHER" neb.in -ni 2

# ph.x: after the pw.x SCF, in the same directory.
QE_EXE=ph.x sbatch -A <account> "$LAUNCHER" ph.in

# Or inside an existing allocation:
bash "$LAUNCHER" pw.in -nk 2
```

The launcher loads the build's modules, runs one MPI rank per GPU
(`-N`/`--gpus-per-node` set the count), and defaults to `OMP_NUM_THREADS=1` and
`OMP_TARGET_OFFLOAD=MANDATORY`. `QE_EXE` selects `pw.x` (default), `neb.x`, or
`ph.x`; arguments after the input file are passed to the program.

Distribute work over GPUs with k-point pools (`-nk <ranks>`, at most the number
of k-points) or NEB images (`-ni <ranks>`). Without them, ranks share the
plane-wave/FFT grid and every FFT moves data between device and host for MPI:
the 64-atom, one-k-point SCF took 96 s on two GPUs, against 7 s on one.
`neb.x` exits with status 1 when the path does not converge within
`nstep_path`, which the launcher reports as a failed job.

## Verifying GPU execution

`OMP_TARGET_OFFLOAD=MANDATORY` and a GPU allocation do not show that a program
used the GPU: a binary without target regions passes both. The launcher offers
two checks, which can be combined.

**Utilization telemetry.** As on Frontier and Perlmutter, setting
`MATSIM_QE_GPU_TELEMETRY_DIR` makes the launcher sample `rocm-smi` on every
allocated node during the run (through `deployments/common/qe_gpu_telemetry.sh`),
keep the log in that directory, and fail if no nonzero GPU utilization or
device-memory activity is observed:

```bash
MATSIM_QE_GPU_TELEMETRY_DIR=$PWD/qe-gpu-telemetry \
  sbatch -A <account> -N 2 "$LAUNCHER" pw.in -nk 2
```

A CPU-only `pw.x` run with a GPU allocated fails this check (job 456534); the
GPU build passes it, including a run of a few seconds (jobs 456533, 456535).

Lux nodes are shared, so the check must not count GPUs that QE does not run
on. Slurm hides other jobs' GPUs from `rocm-smi` (a two-GPU job on an
eight-GPU node sees two). Within a job, the launcher records how many GPUs per
node QE runs on, and validation fails if the samples list more: activity there
could belong to another step. A CPU-only `pw.x` on one GPU of a two-GPU job,
with the other GPU kept busy by a second step, used to pass and is now
rejected. Request exactly the GPUs the run uses when telemetry is enabled.

**Kernel trace.** `QE_GPU_TRACE=1` runs every rank under `rocprofv3`; the
launcher then prints the GPU kernel dispatches per rank and fails unless each
rank dispatched OpenMP target kernels:

```text
GPU kernel dispatches per MPI rank (.../qe-gpu-trace-456582):
  rank-0-lux386: 162933 total, 89827 OpenMP target
  rank-1-lux387: 81078 total, 44754 OpenMP target
All 2 ranks ran OpenMP target kernels on a GPU.
```

Traces (`trace_kernel_trace.csv`, `trace_memory_copy_trace.csv`) are written
to `qe-gpu-trace-<jobid>/rank-<n>-<host>/`. The launcher refuses to start if
that directory already holds rank traces, so an earlier run cannot be counted
as evidence; for several traced runs in one allocation, set `QE_GPU_TRACE_DIR`
for each. Tracing adds overhead; leave it off for production runs.

## Validation

All runs used the executables installed by the recipe (patch SHA-256
`edc1c1e1…`), one OpenMP thread per rank, and `OMP_TARGET_OFFLOAD=MANDATORY`.
The CPU reference is the same patched source built without OpenMP offload and
ROCm. Inputs marked "QE" are from QE's `test-suite` or `NEB/examples`.

Launcher, with telemetry and kernel trace both enabled:

| Program | Layout | Result |
|---|---|---|
| `pw.x`, Si₆₄, 3 k-points | 2 nodes × 1 GPU, `-nk 2` (job 456582) | −506.92071160 Ry; telemetry pass; 162,933 and 81,078 kernel dispatches |
| `neb.x`, H₂+H (QE `neb1`) | 1 node × 2 GPUs, `-ni 2` (job 456583) | 0.187406 eV; telemetry pass; 160,642 and 160,491 kernel dispatches |
| `ph.x`, Si at Γ (QE `ph_base`) | 1 GPU (jobs 456584, 456585) | optical mode 510.15 cm⁻¹; telemetry pass; 321,178 kernel dispatches |

`pw.x`:

| Case | Result |
|---|---|
| Si₂ with a displaced atom, `conv_thr` 1e-11, 1 and 2 ranks (job 456594) | Energy −15.78841763 Ry, forces, and stress equal to the CPU build to all printed digits |
| Si₆₄, 1 k-point, 1 GPU and 2 GPUs without pools (job 456594) | −506.72926206 Ry, equal to an 8-rank CPU run |
| 70 QE inputs: `pw_uspp`, `pw_pawatom`, `pw_lsda`, `pw_lda+U`, `pw_b3lyp`, `pw_hse`, `pw_noncolin`, `pw_spinorbit` (job 456592) | 68 agree with the CPU build (energy within 1e-5 Ry; force, pressure, magnetization, Fermi level) and with QE's benchmarks within the test-suite tolerances; GPU kernels recorded in all 70 |
| The other 2: `uspp-cg`, `lsda-cg` (CG solver, default `conv_thr`) | Energies agree; Fermi level differs by 2 meV. With `conv_thr` 1e-11 energies and Fermi level agree to 1e-4 eV (job 456781) |
| Seven of those inputs with `-nk 2` on 2 GPUs (job 456782) | Energy, force, and pressure equal to the CPU build with the same layout (QE itself refuses hybrid-functional stress with pools) |
| Every LDA and GGA functional code in QE's XC library, polarized and unpolarized, 281 cases | Device and host values agree to 1e-9 relative |

`neb.x` (job 456593), all with the same result on the CPU build:

| Case | Result |
|---|---|
| QE `neb0`, `neb1`, `neb2` (H₂+H; spin-polarized, ultrasoft, climbing image) | Barriers 0.204270, 0.187406, 0.204236 eV; within 4 µeV of QE's references |
| H₂+H with a 2×2×2 k-point grid | All image energies agree to 1e-7 eV |
| Si vacancy hop, 7 atoms, 2×2×2 k-points, 6 path steps | Barrier 0.696172 eV; image energies agree to 3e-6 eV |
| QE `neb1` and the Si vacancy hop with `-ni 2` on 2 GPUs | Same barriers; kernels on both ranks, each on its own GPU |

`ph.x` (jobs 456595–456597): 35 `pw.x` and `ph.x` steps from QE's `ph_base`,
`ph_metal`, `ph_U_metal_us`, `ph_U_insulator_us`, `ph_U_metal_paw`,
`ph_U_insulator_paw`, `ph_Ni_nc_spinorbit_mag`, `ph_insulator_us_magn`,
`ph_insulator_paw_magn`, `ph_2d`, and `ph_1d` suites. All agree with the CPU
build and QE's benchmarks within QE's test-suite tolerances (frequencies 2
cm⁻¹, dielectric tensor and effective charges 0.05). Frequencies differ from
the CPU build by at most 1.4 cm⁻¹ for modes below 100 cm⁻¹ (acoustic and soft
modes) and 0.7 cm⁻¹ for the others. GPU kernels were traced for the `ph_base`
steps.

## Module-stack isolation from matsim-agents Python

Do not mix this QE toolchain with the matsim-agents Python/ML environment in
the same shell. The launcher resets and reloads modules; couple QE jobs to
other workflow steps through files until a Lux runtime path is integrated.
The telemetry helper runs with the compute nodes' system Python 3.9.

## References

- [OLCF Lux User Guide](https://docs.olcf.ornl.gov/systems/lux_user_guide.html)
- [Quantum ESPRESSO documentation](https://www.quantum-espresso.org/documentation/)
- [HPC platform status](hpc-platforms.md)
