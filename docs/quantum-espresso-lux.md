# Quantum ESPRESSO on Lux (AMD MI355X, gfx950)

This page documents how matsim-agents builds and runs Quantum ESPRESSO (QE)
with AMD GPU offload on OLCF Lux: `pw.x`, `neb.x`, `ph.x`, `hp.x`, and the
post-processing tools `pp.x`, `dos.x`, `projwfc.x`, and `bands.x`. A CPU-only
companion build of the same source adds `q2r.x`, `matdyn.x`, `dynmat.x`, and
`epw.x`. Lux uses AMD MI355X GPUs (target architecture `gfx950`) and does not
provide the Cray programming environment; do not reuse Frontier's `gfx90a`
build flags or binaries. Source code, build trees, and install prefixes live
under `external/quantum-espresso/lux/` (gitignored). The recipe itself is
committed under `deployments/lux/setup/` and `deployments/lux/launchers/`.

## Status and support boundary

`pw.x`, `neb.x`, `ph.x`, and `hp.x` built with this recipe run on the GPUs:
`rocprofv3` records OpenMP target, rocBLAS, and rocFFT kernel dispatches on
every MPI rank, and SCF energies, forces, stress, NEB barriers, phonon
frequencies, and Hubbard parameters agree with a CPU build of the same source
(see [Validation](#validation)). The following limits apply:

- Only the executables listed above are built. Other QE executables are not
  supported.
- The GPU-built `pp.x`, `dos.x`, `projwfc.x`, and `bands.x` read GPU `pw.x`
  results and give the same output as the CPU-built tools, but they compute on
  the CPU: each dispatches fewer than 30 GPU kernels, all during setup. The
  GPU checks in [Verifying GPU execution](#verifying-gpu-execution) say
  nothing useful about them.
- `q2r.x`, `matdyn.x`, `dynmat.x`, and `epw.x` have no GPU code and exist only
  in the CPU build. `epw.x` accepts `pw.x` and `ph.x` results from either
  build.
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
  phonon test suites; Hubbard U and V from all 11 of QE's `hp.x` test suites;
  charge-density, DOS, projected-DOS, and band post-processing for
  norm-conserving, ultrasoft, PAW, spin-polarized, and spin-orbit cases. Every
  LDA and GGA functional in QE's internal library gives the same values on
  host and device.
- Hubbard corrections (DFT+U, +J, +V, background states, noncollinear): the
  Hubbard potential is applied on the GPU and the projections for the
  occupation matrices are computed there, in addition to the Hubbard forces
  that QE's branch already had on the GPU (see
  [GPU code added by the patch](#gpu-code-added-by-the-patch)). The plane-wave
  sums of the Hubbard stress and of the Hubbard terms in the self-consistent
  response of `ph.x` and `hp.x` also run on the GPU. The other Hubbard terms
  of `ph.x` (the bare perturbation and the dynamical-matrix terms) still run
  on the CPU.
  `Hubbard_projectors = 'pseudo'` does not use this code; it goes through the
  nonlocal pseudopotential.
- `ph.x`, `hp.x`, and the post-processing tools were run on one GPU with one
  MPI rank only; `pw.x` and `neb.x` also on two GPUs and two nodes.
- Not tested: meta-GGA, van der Waals functionals, libxc, real-space
  projectors, task groups, molecular dynamics, the other `pw.x` test-suite
  directories, NEB with FCP or GC-SCF, and the phonon suites for AHC,
  restart, multipoles, two-chemical-potential, and electron-phonon
  interpolation.
- GPU performance is qualified only for the cases below. On the small
  validation inputs one GPU is slower than a few CPU cores. Timed one run at a time, without tracing (job
  457823, wall time reported by QE): the 64-atom silicon SCF takes 7.2 s on
  one GPU, 12.6 s on one CPU core, and 4.0 s on eight CPU ranks; the QE
  `ph_metal` electron-phonon run takes 212 s on one GPU and 11 s on one CPU
  core, and the `ph_base` silicon phonon at X 22 s and 1.4 s; `hp.x` for
  LiCoO₂ (QE `hp_insulator_us`) takes 40 s on one GPU, 11 s on one CPU core,
  and 5 s on four CPU ranks; QE's `neb1` example takes 23 s on one GPU and
  7 s on one CPU core. The 64 `pw.x` feature inputs that run without a
  preceding SCF take 829 s in total on one GPU and 382 s on one CPU core
  (elapsed time of the job steps). These timings predate
  `qe-lux-gpu-port.patch`. For a larger system, a 128-atom W-alloy SCF on 8
  GPUs (`-nk 8`, three SCF iterations) took 11m28 without that patch and
  7m04 with it, with the same total energy (−82706.09326919 Ry), on
  development builds. Those outputs were not kept and the input is lost, so
  the figure is not reproducible. Its replacement, the committed input
  [`deployments/lux/benchmarks/qe-walloy128-pw.in`](../deployments/lux/benchmarks/qe-walloy128-pw.in)
  (128 atoms, W-Ta-Mo-Cr-Hf, PAW, three SCF iterations, `-nk 8` on 8 GPUs of
  one node), takes 494 s with a build without the patch, 156 s with the patch
  (`f90103ec…`, job 459792; `47ac73d3…`, job 460192), and 403 s with the patch
  and `QE_ROCSOLVER=0`, so most of the gain is the rocSOLVER subspace
  diagonalization. The total energy is the same at every SCF iteration in all
  of these runs (−81219.65371749 Ry after the third). Average GPU utilization
  sampled by `rocm-smi` was 17.5 % without the patch and 51.3 % with it.
- GPU-aware MPI and batched FFTs are disabled. Spread work over GPUs with
  k-point pools or NEB images (see [Run](#run)).
- matsim-agents runtime pieces exist (`lux` resource preset, `_qe-step-lux.sh`,
  `_qe-neb-step-lux.sh`, `run-active-learning-lux.sh`) but are tested with a stubbed
  `srun` only, not yet on Lux hardware.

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
- GPU offload via OpenMP target (`QE_ENABLE_OFFLOAD`) with rocBLAS,
  rocSOLVER, and hipFFT/rocFFT (`QE_ENABLE_ROCM`), targeting `gfx950`.
- GPU build: `pw.x`, `neb.x`, `ph.x`, `hp.x`, `pp.x`, `dos.x`, `projwfc.x`,
  and `bands.x`. The GPU port covers the plane-wave SCF engine; `neb.x` uses
  it through `pw.x`'s routines, and `ph.x` and `hp.x` add offloaded
  application of the Hamiltonian in the linear-response solver they share.
- CPU build (optional, `build-qe-cpu-lux.sh`): the same eight executables plus
  `q2r.x`, `matdyn.x`, `dynmat.x`, and `epw.x`, from the same patched source
  without OpenMP offload and ROCm. It supplies the tools that have no GPU
  code and the reference for checking GPU results. It is built with OpenMP
  threads and ScaLAPACK (`amdscalapack`) by default; `QE_CPU_OPENMP=0
  QE_CPU_SCALAPACK=0` gives the MPI-only build the validation below used.
  Its modulefile sets `OMPI_MPI_THREAD_LEVEL=serialized`. Without it, runs that
  use ScaLAPACK finish their calculation but abort in `MPI_Finalize` (exit 134,
  assertion in `mca_pml_ucx_cleanup`). QE requests `MPI_THREAD_MULTIPLE`, which
  turns on Open MPI's locks. Open MPI 5.0.10's `pml/ucx` then clears the Fortran
  handles of requests from Fortran `MPI_ISEND` (LAXlib's matrix redistribution)
  after it has destroyed their table. QE calls MPI from threads only inside
  `!$omp single`, so `serialized` is enough, and it costs no time: the 128-atom
  W-alloy takes 583 s (128×1) and 785 s (64×2), against 581 s and 781 s at
  `MPI_THREAD_MULTIPLE`.
  `validation/harness/cpu-thread-level-check.sh` reproduces the abort and checks
  the setting (job 461105: the three ScaLAPACK runs abort at `multiple`; all
  four runs exit 0 at `serialized`).

## Toolchain (pinned)

| Component | Version | Purpose |
|---|---|---|
| `rocm` | 7.2.4 | AMD GPU runtime, rocBLAS, hipFFT; override with `ROCM_MODULE` |
| rocSOLVER | from `rocm` 7.2.4 | GPU subspace diagonalization added by `qe-lux-gpu-port.patch`; the GPU build requires it (CMake `find_package(rocsolver)`, linked as `roc::rocsolver` with `QE_ENABLE_ROCM`). The CPU build does not use it |
| `amd-llvm` | 7.2.4 | `amdclang`, `amdclang++`, `amdflang` (LLVM Flang 22); override with `AMD_LLVM_MODULE` |
| `openmpi` | 5.0.10 | MPI; override with `MPI_MODULE` |
| `amdfftw` | 5.3 | host FFTW; override with `FFTW_MODULE` |
| `amdblis`, `amdlibflame` | 5.3 | AOCL BLAS/LAPACK; override with `AMDBLIS_MODULE`, `AMDLIBFLAME_MODULE` |
| `amdscalapack` | 5.3 | AOCL ScaLAPACK, CPU build only (`QE_CPU_SCALAPACK=1`, the default); override with `SCALAPACK_MODULE` |

The script uses `cmake` (3.27 or newer, for AOCL support) and `git` from the
current environment; set `CMAKE_MODULE` and `GIT_MODULE` if they must be
loaded.

## Build

Lux compute nodes have no network access. Fetch and patch the sources on a
login node, then build on a login node with modest parallelism or on a compute
node. From the matsim-agents root:

```bash
# Login node: clone QE, fetch submodules, apply the Lux patches.
PREPARE_ONLY=1 bash deployments/lux/setup/build-qe-gpu-lux.sh

# Login node, or inside a compute-node allocation:
NCORES=16 bash deployments/lux/setup/build-qe-gpu-lux.sh

# Optional CPU-only companion build (q2r.x, matdyn.x, dynmat.x, epw.x, and
# CPU builds of the GPU executables):
NCORES=16 bash deployments/lux/setup/build-qe-cpu-lux.sh
```

The two builds share `src/` and are otherwise independent; the CPU script
takes the same overrides as the GPU script.

Compilation cross-targets the GPU and does not need a GPU allocation. A clean
GPU build takes about 15 minutes with 8 processes.

Rebuilding from the same source directory reproduces the GPU executables bit
for bit (job 456781, and again after the five other executables were added).
A build in another directory does not: the executables embed the absolute
path of the source directory (1,550 times in `pw.x`), so their hashes differ.
A build from a fresh clone of this repository, made with the commands above,
was therefore checked by its results: the `hp.x`, post-processing, and
`q2r.x`/`matdyn.x`/`dynmat.x` chains of the [Validation](#validation) section
all pass with it (job 457942).

### Layout (defaults)

```text
external/quantum-espresso/lux/
├── src/                      # QE develop_omp5 at the pinned commit, patched
├── build-gpu/                # CMake build tree, cmake.log, build.log
├── install-gpu/bin/          # pw.x neb.x ph.x hp.x pp.x dos.x projwfc.x bands.x
├── qe-build-record.txt       # commit, patch hashes, modules, executable hashes
├── build-cpu/                # CPU build tree (build-qe-cpu-lux.sh)
├── install-cpu/bin/          # the eight above plus q2r.x matdyn.x dynmat.x epw.x
├── qe-build-record-cpu.txt
└── modulefiles/quantum-espresso/
    ├── develop_omp5-gpu.lua  # written by the GPU build
    └── develop_omp5-cpu.lua  # written by the CPU build
```

Useful overrides:

```bash
QE_PREFIX=/path/to/qe-lux bash deployments/lux/setup/build-qe-gpu-lux.sh
CLEAN_BUILD=0 bash deployments/lux/setup/build-qe-gpu-lux.sh   # reuse build-gpu/
EXTRA_CMAKE_ARGS="-DSOME_OPTION=ON" bash deployments/lux/setup/build-qe-gpu-lux.sh
```

`QE_COMMIT`, `QE_PATCH`, and `WANNIER90_PATCH` select another revision and
patches; the patches are written against the pinned commit and other revisions
are untested.

### QE source with the Lux patches applied (fork)

The patched QE source is also published as a git repository, for reading the
changes as commits or building without the patch step:

- Repository: <https://github.com/allaffa/q-e>
- Branch `lux-gpu-port`, pinned commit
  `1931ec6fa7a73f8a9c360b1009e14115d9030243`: upstream `develop_omp5` at
  `50d1c488aa070cfcf3a3b27b74853626837c0adf`, plus
  `qe-develop-omp5-lux-amdflang.patch`, plus `qe-lux-gpu-port.patch` (one
  commit per GPU change), plus the Wannier90 submodule moved to the fork
  below.
- Branch `lux-pinned`, commit `463280d9f119a092669ec3002c09ac575742b804`:
  upstream plus the toolchain patch and the Wannier90 submodule change,
  without the GPU port.
- Wannier90 submodule: <https://github.com/allaffa/wannier90>, branch
  `lux-amdflang`, commit `edcbecd807b421fa37adb6ff35c939511ff8244d`, which is
  upstream Wannier90 `1d6b187374a2d50b509e5e79e2cab01a79ff7ce1` (the commit
  QE pins) plus `wannier90-lux-amdflang.patch`. The fork's `.gitmodules`
  points at it, and `external/submodule_commit_hash_records` records it, as
  QE's CMake requires.

A clone of the fork at `3c00d7f6` (the previous GPU commit), with its submodules, has the same files as
upstream with all three patches applied, except `.gitmodules` and
`external/submodule_commit_hash_records` (checked with `diff -r` on two
trees prepared by the script). The script reports all three patches as
already applied.

To build from the fork, point the script at it:

```bash
QE_REPO=https://github.com/allaffa/q-e.git \
QE_VERSION=lux-gpu-port \
QE_COMMIT=1931ec6fa7a73f8a9c360b1009e14115d9030243 \
PREPARE_ONLY=1 bash deployments/lux/setup/build-qe-gpu-lux.sh   # login node
```

then run the build as usual with the same three variables. Use a new
`QE_PREFIX` or `SRC_DIR` if a clone of upstream already exists there: the
script does not change the remote of an existing source tree. To clone by hand:

```bash
git clone --branch lux-gpu-port https://github.com/allaffa/q-e.git
cd q-e && git checkout --detach 1931ec6fa7a73f8a9c360b1009e14115d9030243
git submodule sync
git submodule update --init external/devxlib external/mbd external/wannier90
```

When the QE patches change, update the fork's `lux-gpu-port` branch and the
commit given here together; when the Wannier90 patch changes, update the
Wannier90 fork, the gitlink, and `submodule_commit_hash_records` together.

### Workarounds baked into the build script

`develop_omp5` was developed against the Cray compiler and its HIP-based
OpenMP runtime. The script applies
[`patches/qe-develop-omp5-lux-amdflang.patch`](../deployments/lux/setup/patches/qe-develop-omp5-lux-amdflang.patch)
and sets compiler flags for the differences in AMD LLVM Flang and its OpenMP
runtime. A second patch,
[`patches/wannier90-lux-amdflang.patch`](../deployments/lux/setup/patches/wannier90-lux-amdflang.patch),
is applied to the Wannier90 submodule that `epw.x` uses.
The current patches are `qe-develop-omp5-lux-amdflang.patch` SHA-256
`56e1d6199d68…`, `qe-lux-gpu-port.patch` `2a3c78443c1a…`, and
`wannier90-lux-amdflang.patch` `4d5c75c60c63…`. `qe-build-record.txt` in the
install directory records the SHA-256 of each patch the build applied.
A third patch,
[`patches/qe-lux-gpu-port.patch`](../deployments/lux/setup/patches/qe-lux-gpu-port.patch),
moves the main PW hot spots to the GPU: the Davidson preconditioner, the
subspace diagonalization (rocSOLVER; `QE_ROCSOLVER=0` disables it,
`QE_ROCSOLVER_MIN_N` sets the size threshold, default 256), the projectors
(`init_us_2`), and `usnldiag`. The new code is compiled only in the GPU build
(`__OPENMP_GPU` with `__ROCBLAS`); the CPU build contains an empty
`laxlib_rocsolver` module. For its effect on run time, see
[Status](#status-and-support-boundary).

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
  the patch links each of the eight GPU executables through its own library
  only. `-Wl,-z,execstack` is required by AMD Flang.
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
- **`neb.x` and `hp.x` rocBLAS handle.** `pw.x` creates the rocBLAS handle in
  `run_pwscf`, which `neb.x` and `hp.x` do not call; the patch creates it in
  both programs.
- **`neb.x` with images (`-ni`).** Every image's lead rank read the path
  namelist from a unit that only the first rank had opened, which aborts in
  Flang's runtime; the patch reads it on the first rank only.
- **Wannier90 `.bvec` file (`epw.x`, both builds).** Wannier90 3.1 opens the
  file twice on one unit, which Flang's runtime rejects, so every EPW
  Wannierization stopped. The Wannier90 patch removes the second `open`.

The patch also touches the batched-FFT scatter routines and the task-group
gather so that they compile; those code paths are not enabled or validated.

Without GPU-aware MPI, `fft_scatter_omp` copied each slice between device and
host with `omp_target_memcpy_rect`, one small copy per row. With more than
one rank per k-point pool this dominated the run: a 128-atom W-alloy SCF at
`-nk 4` on one node did not finish in 30 min. The patch packs and unpacks the
buffers on the device and moves each with one `target update`; the same run
takes 349 s.

### GPU code added by the patch

Besides the workarounds, the patch moves Hubbard code to the GPU that QE's
branch still ran on the CPU:

- **Hubbard potential (`vhpsi_omp`).** The branch copied the wavefunctions
  from the GPU to the CPU and back in every application of the Hamiltonian to
  add the Hubbard term. The new routine leaves them on the GPU: the two
  products with the Hubbard projectors run there with rocBLAS, and only the
  projector-by-band coefficients pass through the CPU, where the Hubbard
  matrices are applied to them. It covers what the CPU routines `vhpsi` and
  `vhpsi_nc` do: DFT+U, +J, background states, +V, and the noncollinear
  cases, at k-points and at Γ.
- **Occupation matrices.** `new_ns`, `new_nsb`, `new_nsg`, and their
  noncollinear versions project the wavefunctions on the Hubbard projectors
  on the GPU.
- **Device copy of the projectors.** QE rewrites the projectors on the CPU in
  many places (every k-point, every ionic step, the linear-response codes).
  The patch keeps its own copy on the GPU and, before every use, compares
  every element of the CPU projectors with what was last uploaded; it uploads
  them again if any differs, so that no caller has to refresh the copy.
- **Hubbard stress (`stres_hub`).** The products over plane waves (the
  overlaps of the wavefunctions with the projectors and with their strain
  derivatives, and the application of S) run on the GPU with rocBLAS. The
  arrays are uploaded for each product; the loops over atoms and strain
  components stay on the CPU.
- **Hubbard terms of the self-consistent response.** In `adddvhubscf`
  (`ph.x` and `hp.x`), `dnsq_scf` (`ph.x`), `hp_dnsq`, and `hp_dvpsi_pert`
  (`hp.x`), the projections of the wavefunctions and of their response on
  the Hubbard projectors, and the sum that adds the Hubbard term to the
  perturbed potential, run on the GPU in the same way.

The CPU routines are unchanged, so the CPU build remains an independent
reference for this code.

### Updating an existing source tree

The build script applies the patch to an unpatched source tree and recognizes
a tree that already holds the current patch. A tree patched by an earlier
version of this recipe is neither; reset it first (this discards local
changes to the QE sources):

```bash
git -C external/quantum-espresso/lux/src reset --hard
git -C external/quantum-espresso/lux/src clean -fd
git -C external/quantum-espresso/lux/src/external/wannier90 reset --hard
```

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

# hp.x and the post-processing tools, likewise after pw.x.
QE_EXE=hp.x sbatch -A <account> "$LAUNCHER" hp.in
QE_EXE=projwfc.x sbatch -A <account> "$LAUNCHER" projwfc.in

# Or inside an existing allocation:
bash "$LAUNCHER" pw.in -nk 2
```

The launcher loads the build's modules, runs one MPI rank per GPU
(`-N`/`--gpus-per-node` set the count), and defaults to `OMP_NUM_THREADS=1` and
`OMP_TARGET_OFFLOAD=MANDATORY`. `QE_EXE` selects the executable in
`install-gpu/bin` (default `pw.x`); arguments after the input file are passed
to the program.

### 1,024-atom cells: 16 nodes

Run `pw.x` on 1,024-atom cells, pristine or with defects (vacancies,
interstitials, Frenkel pairs), on 16 nodes: 128 MPI ranks, one per GPU, with
k-point pools and `-nd 1`:

```bash
sbatch -A <account> -N 16 --gpus-per-node=8 "$LAUNCHER" pw.in -nk 4 -nd 1
```

The basis for this (owner decision, 2026-12-08) is a 1,024-atom W-alloy SCF
with the `2a3c7844…` build, Open MPI 5.0.10, one rank per GPU:

| Nodes / ranks | `-nk` | Max RAM per rank (QE estimate) | Time per SCF iteration | Result |
|---|---|---|---|---|
| 4 / 32 | 2 | 64.1 GB | about 1,140 s | 1 iteration in 38 min, then cancelled (job 470250) |
| 8 / 64 | 4 | 56.7 GB | about 640 s | 2 iterations in 38 min, then cancelled (job 470251) |
| 16 / 128 | 4 | 35.8 GB | about 400 s | 3 iterations, `JOB DONE`, 23m12 wall (job 470252) |

The cell is the 128-atom benchmark replicated 2×2×2 (25.44 Å, 8,371
bands, `ecutwfc` 40 Ry, 2×2×2 k-points, 8 k-points, three SCF iterations).
The SCF energies agree across layouts: −649739.4142 / −649739.4143 /
−649739.4144 Ry after iteration 1 on 16 / 8 / 4 nodes, and −649548.5255 /
−649548.5199 Ry after iteration 2 on 16 / 8 nodes. None of the runs reported
a LAXlib error, a diagonalization retry, or an MPI abort. The 4- and 8-node
runs did not fail; they were stopped because they were slower. Earlier
8-node runs of the campaign input (180/2160 Ry, 3×3×3 mesh, 14 k-points)
with older builds did not finish SCF iteration 1 in up to 2 h (jobs 467391,
467651, 468072). That input has not been rerun on 16 nodes with this build;
its per-rank memory is higher (QE estimated 298 GB per rank on 8 nodes).

The CPU-only tools do not go through the launcher. Inside an allocation, load
the build's modules and run them with `srun`; they need no GPU:

```bash
module load rocm/7.2.4 amd-llvm/7.2.4 openmpi/5.0.10 amdfftw/5.3 amdblis/5.3 amdlibflame/5.3 amdscalapack/5.3
export OMP_NUM_THREADS=1   # the CPU build is threaded; set threads per rank explicitly
export OMPI_MPI_THREAD_LEVEL=serialized   # avoids the MPI_Finalize abort (see CPU build above)
CPU_BIN="$PROJECT_ROOT/external/quantum-espresso/lux/install-cpu/bin"
srun -n 1 "$CPU_BIN/q2r.x" -in q2r.in
srun -n 4 "$CPU_BIN/epw.x" -nk 4 -in epw.in
```

`epw.x` reads the `pw.x` and `ph.x` results of either build; give it as many
k-point pools as MPI ranks.

`bands.x` on large low-symmetry cells: set `lsym=.false.` in `&bands` unless you need the
band-symmetry labels (`filband.rap`). The band energies (`filband`) are identical either way.
On the 128-atom W-alloy (`deployments/lux/benchmarks/qe-walloy128-pw.in`, point group C_1,
1046 bands, 21 k-points), the symmetry analysis dominates and does not scale with ranks:

| `bands.x` | default (`lsym=.true.`) | `lsym=.false.` |
|---|---|---|
| 1 GPU | 829 s | — |
| 1 CPU rank | 824 s | 232 s |
| 16 CPU ranks | 2356 s | 59 s |

The GPU build gives no speedup for `bands.x`; run it on CPU ranks (jobs 461048, 461176;
`deployments/lux/validation/harness/perf-walloy128-bands.sh`).

### Environment module

Each build script also writes an Lmod modulefile, so that the executables can
be run without the launcher and by other users:

```bash
module use /path/to/matsim-agents/external/quantum-espresso/lux/modulefiles
module load quantum-espresso/develop_omp5-gpu      # or develop_omp5-cpu
srun -n 1 --gpus-per-task=1 pw.x -in pw.in
```

The module loads the toolchain modules the build used, puts the build's `bin`
directory on `PATH`, and sets `QE_ROOT`. The GPU module also sets
`OMP_NUM_THREADS=1` and `OMP_TARGET_OFFLOAD=MANDATORY`, the settings the build
was validated with. The two modules replace each other, because both builds
provide `pw.x`: to run `epw.x` on GPU `pw.x` and `ph.x` results, load the CPU
module for that step. The GPU checks of the launcher
([Verifying GPU execution](#verifying-gpu-execution)) are not available this
way.

To share a build:

- Build into a location the other users can read, with `QE_PREFIX`; the
  default is inside the matsim-agents checkout. Every directory on the path
  needs read and search permission for them.
- Each user runs the `module use` line once per shell, or adds it to a shell
  startup file. `MODULEFILE_DIR` writes the modulefile into another module
  tree instead, for example one a project already uses.
- A module that everyone sees without `module use` has to be installed in the
  system module tree by OLCF.
- The modulefile holds the absolute install path and the names of the
  toolchain modules. Rebuild if the prefix moves or those modules are
  retired.

Both generated modulefiles were checked on a compute node (job 457931): the
silicon SCF through the GPU module dispatched 2,134 GPU kernels and gave the
same energy as through the CPU module after swapping.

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

The `pw.x`, `neb.x`, and `ph.x` runs used the executables installed by the
recipe with patch SHA-256 `edc1c1e1…`. A later revision (`049c9d2b…`) adds
the other executables and builds the same three bit for bit; the `hp.x`,
post-processing, and CPU-tool runs used it. The Hubbard runs below name the
patch they used; the current patch is `56e1d619…`, which differs from
`f4474567…` only in code compiled in the CPU build (an empty `hubbard_omp`
module, without which the CPU build fails from clean sources). All runs used one OpenMP thread
per rank and `OMP_TARGET_OFFLOAD=MANDATORY`. The CPU reference is the same
patched source built without OpenMP offload and ROCm. Inputs marked "QE" are
from QE's `test-suite` or `NEB/examples`.

### GPU port patch (`qe-lux-gpu-port.patch`, SHA-256 `2a3c7844…`)

The results in the rest of this section predate this patch. What has been
checked for it so far:

- On development builds (jobs 459722–459724), phonon frequencies agree with
  the build without the patch within 3e-5 cm⁻¹, and the total energies of a
  k-point SCF (−11039.66698278 Ry) and a Γ-point SCF (−11038.42496306 Ry) are
  identical.
- The recipe was run from clean sources on 2026-12-04, both from upstream plus
  the three patches and from the fork. This found two defects, both fixed in
  the current patch and fork: the CPU build stopped in LAXlib because the
  whole `laxlib_rocsolver` module was inside the GPU guard, and the fork did
  not configure until `submodule_commit_hash_records` named the Wannier90
  commit.
- The standard set below, rerun with the executables of the previous patch
  (`f90103ec…`, built by the recipe from upstream; jobs 459788–459791), found
  a defect in that patch: noncollinear and spin-orbit SCF runs went wrong
  (8 of the 70 `pw.x` inputs, besides the two CG inputs described below,
  and the noncollinear DFT+U, `hp.x`, and post-processing cases). The
  Davidson preconditioner mapped `h_diag(1:n,1:npol)` and
  `s_diag(1:n,1:npol)` to the GPU; the arrays are allocated `(npwx,npol)`, so for `npol = 2` that section is not contiguous
  and the second spinor component was preconditioned with the wrong data. The
  next patch (`47ac73d3…`, fork commit `3c00d7f6`) maps the whole arrays;
  on a development build the affected inputs then agreed with the CPU build
  (12 of 12, job 459907).
- On 2026-12-04 every earlier build was deleted and both builds were made
  again by the recipe from a fresh clone of upstream with the current
  patches (GPU 524 s, job 460381; CPU 298 s, job 460382). These are the
  executables in `release/develop_omp5-{gpu,cpu}-47ac73d3` and the
  environment modules. The standard set, rerun with them (jobs
  460394–460400), gives the following:
  - Both modules give −15.78841763 Ry for Si₂.
  - `pw.x`: 68 of 70 pass; the 2 that do not are the CG inputs below.
  - `ph.x`: 35 of 35 pass.
  - `hp.x`: 24 of 24 pass.
  - Post-processing: 31 of 31 pass.
  - Phonon tools: 16 of 16 pass.
  - `pw_lda+U`: 17 of 17 on one rank, 17 of 17 on two ranks, and 16 of 16
    with `-nk 2`.
  - The NEB cases and the silicon checks agree with the CPU build.
  - The W-alloy benchmark takes 157 s (404 s with `QE_ROCSOLVER=0`).
  - The g_psi inputs pass 12 of 12, also when the harness is installed from
    the repository into a fresh directory (job 460456).

  There are two other differences, and neither is a defect:
  - The `ph_U_metal_us` Fe SCF takes 27 iterations on the GPU and 20 on
    the CPU, and QE's benchmark takes 23. The energy, Fermi level,
    magnetization, and the phonon frequencies that follow agree, and both
    builds are within QE's own tolerance (±5) of the benchmark. The
    iteration count is not repeatable on this machine (see above), so the
    harness still flags it rather than widening its tolerance.
  - `hse-si222.in` stops in QE's `setup` with `-nk 2` on both builds,
    because QE does not compute hybrid-functional stress with pools. It is
    no longer in the pools check; `hse-si222-nostress.in` covers HSE with
    pools (−15.84465177 Ry on every build and layout, job 460399).
- The device-side `fft_scatter_omp` pack (fork commit `ccd62dd3`) has been
  checked only on the 128-atom W-alloy benchmark, not on the standard set.
  `-nk 8` (scatter not used) reproduces −81219.65371749 Ry exactly; `-nk 4`
  gives −81219.65378017 Ry in 349 s, where the build without it did not
  finish in 30 min (jobs 467733, 467920, 467963). With more than two ranks
  per pool, the parallel Cholesky in `pcdiaghg` (`laxlib_pzpotrf`) stops with
  code 40; with `-nd 1`, `-nk 2` gives −81219.65189854 Ry in 628 s (job
  467968). That defect and the 1.8e-3 Ry difference are not yet resolved.
- Fork commit `e7dee306` fixes three things in the Davidson solver and
  setup:
  - Data races in two collapsed target loops in `cegterg.f90`, where the
    block bounds were shared between threads.
  - `pcegterg` now copies the whole `psi` back from the GPU after `g_psi`.
    AMD Flang 7.2 silently skips `target update` of 2-D sections that do
    not start at the lower bound, which broke `-nd` > 1.
  - On GPU builds `ndiag` now defaults to 1, and `pw.x` warns when `-nd` > 1
    is given. With Open MPI 5.0.10 and UCX, ranks 1..n-1 abort in
    `MPI_Finalize` (rc 134, after JOB DONE, numerics unaffected) when the
    diagonalization is distributed; `OMPI_MCA_pml=ob1` or `-nd 1` avoid it.
  With 4 GPU ranks, `-nd 4` now reaches −9754.38653418 Ry in 29 iterations,
  the same as the CPU build. Job 469969 shows the same energy with UCX and
  `-nd 4` (rc 134, 729 s), with `ob1` and `-nd 4` (rc 0, 211 s), and with UCX
  and `-nd 1` (rc 0, 235 s). DFT+U on 4 ranks passes 4 of 4 against the CPU
  build (job 469937). The standard set has not been rerun with this commit.
- Fork commit `1931ec6f` targets round-0
  54-atom frames that stopped mid-SCF with scattered exit codes (1–249)
  and no message in `pw.out`:
  - `lax_error__` writes to unit `*`, which is `/dev/null` on every rank
    but the first. A subspace-diagonalization failure in another k-point
    pool therefore aborted with exit code = LAPACK `info` and no output.
    The error, rank, and code now also go to stderr.
  - When `ZHEGVX`/`DSYGVX` report that some eigenvectors failed to
    converge (0 < `info` ≤ n), `cdiaghg`/`rdiaghg` retry once with the
    full-spectrum `ZHEGV`/`DSYGV` instead of stopping.

Launcher, with telemetry and kernel trace both enabled:

| Program | Layout | Result |
|---|---|---|
| `pw.x`, Si₆₄, 3 k-points | 2 nodes × 1 GPU, `-nk 2` (job 456582) | −506.92071160 Ry; telemetry pass; 162,933 and 81,078 kernel dispatches |
| `neb.x`, H₂+H (QE `neb1`) | 1 node × 2 GPUs, `-ni 2` (job 456583) | 0.187406 eV; telemetry pass; 160,642 and 160,491 kernel dispatches |
| `ph.x`, Si at Γ (QE `ph_base`) | 1 GPU (jobs 456584, 456585) | optical mode 510.15 cm⁻¹; telemetry pass; 321,178 kernel dispatches |
| `hp.x`, BN (QE `hp_insulator_paw`) | 1 GPU (jobs 457772, 457773) | U(N 2p) 12.3663 eV; telemetry pass; 65,520 kernel dispatches |
| `pp.x`, `dos.x`, `projwfc.x`, `bands.x`, Ni PAW | 1 GPU (jobs 457774–457777, 457789, 457790) | Output files equal to the CPU-built tools (largest difference 1e-7); `projwfc.x` dispatched 27 kernels |

`pw.x`:

| Case | Result |
|---|---|
| Si₂ with a displaced atom, `conv_thr` 1e-11, 1 and 2 ranks (job 456594) | Energy −15.78841763 Ry, forces, and stress equal to the CPU build to all printed digits |
| Si₆₄, 1 k-point, 1 GPU and 2 GPUs without pools (job 456594) | −506.72926206 Ry, equal to an 8-rank CPU run |
| 70 QE inputs: `pw_uspp`, `pw_pawatom`, `pw_lsda`, `pw_lda+U`, `pw_b3lyp`, `pw_hse`, `pw_noncolin`, `pw_spinorbit` (job 456592) | 68 agree with the CPU build (energy within 1e-5 Ry; force, pressure, magnetization, Fermi level) and with QE's benchmarks within the test-suite tolerances; GPU kernels recorded in all 70 |
| The other 2: `uspp-cg`, `lsda-cg` (CG solver, default `conv_thr`) | Energies agree; Fermi level differs by 2 meV. With `conv_thr` 1e-11 energies and Fermi level agree to 1e-4 eV (job 456781) |
| Seven of those inputs with `-nk 2` on 2 GPUs (job 456782) | Energy, force, and pressure equal to the CPU build with the same layout (QE itself refuses hybrid-functional stress with pools) |
| Every LDA and GGA functional code in QE's XC library, polarized and unpolarized, 281 cases | Device and host values agree to 1e-9 relative |
| The 17 `pw_lda+U` inputs with the Hubbard potential and occupation projections on the GPU (patch `8c30458e…`, job 457974): U, U+J, background states, U+V, noncollinear, Γ-only, atomic and ortho-atomic projectors, forces and stress | Total and Hubbard energy, forces, pressure, magnetization, Fermi level, and occupation traces equal to the CPU build to the printed digits, except one force component and one Hubbard energy that differ by 1e-8 |

`neb.x` (job 456593), all with the same result on the CPU build:

| Case | Result |
|---|---|
| QE `neb0`, `neb1`, `neb2` (H₂+H; spin-polarized, ultrasoft, climbing image) | Barriers 0.204270, 0.187406, 0.204236 eV; within 4 µeV of QE's references |
| H₂+H with a 2×2×2 k-point grid | All image energies agree to 1e-7 eV |
| Si vacancy hop, 7 atoms, 2×2×2 k-points, 6 path steps | Barrier 0.696172 eV; image energies agree to 3e-6 eV. The path is not converged after 6 steps, so `neb.x` exits with status 1 on both builds |
| Same, `nstep_path` 60 (job 459834) | Converged in 14 steps on both builds; barrier 0.695443 eV |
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

`hp.x` (job 457718; CPU runs in job 457692): 24 `pw.x` and `hp.x` steps from
all 11 of QE's `hp_*` suites, covering ultrasoft and PAW pseudopotentials,
insulators and metals, collinear magnetism, noncollinear spin-orbit cases,
and inter-site V. Hubbard U and V agree with the CPU build within 1e-4 eV and
with QE's benchmarks within 3e-4 eV. `hp_soc_U_us_magn` stops with "Fermi
energy shift too big" on both builds, as QE's own benchmark does. Every
`hp.x` run was traced: 65,520 to 7,455,473 GPU kernel dispatches.

After the Hubbard potential and the occupation projections moved to the GPU
(patch `8c30458e…`), the same 24 `hp.x` steps and the 10 steps of the four
`ph_U_*` phonon suites were rerun (job 457999). All `hp.x` and `ph.x` results
agree with the CPU build and QE's benchmarks as before, and 33 of the 34
Hubbard `pw.x` inputs take the same number of SCF iterations as before the
change. The exception is the Fe SCF of `ph_U_metal_us` (`conv_thr` 1e-13),
whose iteration count is not repeatable on this machine: in five runs each
(job 458063) the CPU build took 22, 22, 27, 27, and 28 iterations (20 in an
earlier run), the GPU build before the change 22 every time, and the GPU
build after it 27 every time (25 in one earlier run). Energy, Fermi level,
and magnetization are the same in all of these runs. Why the GPU build
before the change is repeatable and the other two are not was not
investigated.

The check that decides whether the projectors are uploaded again first
compared six rows of each projector and now compares all of them (patch
`3a3c4f36…`). With that patch the 17 `pw_lda+U` inputs, the 24 `hp.x` steps,
and the 10 `ph_U_*` steps were run again (job 458121), from `build-gpu`
rather than a fresh installation of the recipe. The results are as above: the
`pw_lda+U` energies, forces, stress tensors, and occupations equal the CPU
build to the printed digits except two force components and one Hubbard energy
that differ by 1e-8, and the Fe SCF again took 27 iterations. The run
time of the 34 `hp.x` and `ph.x` chain steps did not increase (2071 s, against
2203 s for a build with the six-row check run the same way in job 458086). The
six-row check did miss changes when the projectors carry no overlap with
neighboring atoms: for Fe and H with norm-conserving pseudopotentials in a
5.5 × 5.5 × 79.75 bohr cell with one k-point, relaxed in the plane, the build
with that check gave a second SCF energy 2.5e-4 Ry from the CPU build and
stopped after three ionic steps at a different structure (job 458154). With
the current check the four energies and total forces equal the CPU build to
the printed digits (jobs 458163, 458164). The same cell with ultrasoft Fe and
O did not trigger it (job 458142).

With the Hubbard stress and the response terms on the GPU as well (patch
`6cdf41fb…`), the same 17 `pw_lda+U` inputs, 24 `hp.x` steps, and 10
`ph_U_*` steps were run from `build-gpu` (job 458128). Twelve of the
`pw_lda+U` inputs compute the stress (U, U+J, U+V, background states,
Γ-only, noncollinear, atomic and ortho-atomic projectors); every component
of their stress tensors equals the CPU build to the eight printed decimals
in Ry/bohr³, and the other quantities agree as before (one force component
differs by 6e-8 Ry/bohr and one Hubbard energy by 1e-8 Ry). Hubbard U and V
from `hp.x` agree with the CPU build within 1e-4 eV, and the `ph_U_*`
frequencies within 0.08 cm⁻¹; the Fe SCF again took 27 iterations. These
runs were not traced, so the number of GPU kernels dispatched by the new
code was not recorded. They used `build-gpu`, not an installation made by the
recipe. Separately, the recipe was run from pristine sources into a new
prefix (job 458175): it applied this patch and built all eight GPU
executables in 561 s. The runs above were not repeated with those
executables.

Two MPI ranks on two GPUs without pools exposed an error in QE's own
`dndtau_k` (`PW/src/force_hub.f90`): for a Hubbard background channel with
ultrasoft pseudopotentials, the ultrasoft term of the projection derivative
was added on the GPU without being copied there. For QE's
`lda+U_background_one_channel` input the total force then changed from run
to run (0.048696, 0.068123, and 0.078227 Ry/bohr; the CPU build gives
0.071841 with the same layout, jobs 458175, 458228, and 459155), while one
rank and `-nk 2` gave the CPU value. Patch `f4474567…` adds the copy: three
runs of that input on two ranks without pools each give 0.071841 Ry/bohr
(`build-gpu`, job 459176). In the same job the 17 `pw_lda+U` inputs agree
with the CPU build within the tolerances above when both use the same
layout: 17 of 17 on one rank, 17 of 17 on two ranks without pools, and 16
of 16 on two ranks with `-nk 2` (the Γ-only input has one k-point). The CPU
build on two ranks differs from the CPU build on one rank by more than those
tolerances (Hubbard energy up to 7e-7 Ry, different SCF iteration counts),
so a GPU run is compared with a CPU run of the same layout. The recipe was
not rerun with this patch.

Post-processing tools (job 457692): four chains (Si norm-conserving; Ni
ultrasoft and Ni PAW, both spin-polarized; Pt ultrasoft with spin-orbit) of
GPU `pw.x` SCF and band runs followed by `pp.x` (charge density, spin
polarization, PAW all-electron density), `dos.x`, `projwfc.x`, and `bands.x`,
27 steps. The 47 data files written agree with the same chains run with the
CPU build to 1e-7. The tools dispatched 3 to 27 GPU kernels each.

CPU build (job 457692):

| Case | Result |
|---|---|
| `epw.x`: 62 `pw.x`, `ph.x`, `q2r.x`, and `epw.x` steps of QE's `epw_base`, `epw_trev`, `epw_trev_uspp`, `epw_trev_paw`, `epw_metal`, `epw_soc`, `epw_polar`, `epw_pl`, and `epw_mob` suites, one rank | All agree with QE's benchmarks within the test-suite tolerances |
| The same 62 steps with `pw.x` and `ph.x` from the GPU build (32 steps) feeding CPU `q2r.x` and `epw.x` | All agree with the all-CPU chain and with QE's benchmarks within the same tolerances |
| `epw.x` with 4 ranks and `-nk 4` (QE `epw_base`, first step) | Same results as one rank |
| `q2r.x`, `matdyn.x`, `dynmat.x`: QE `ph_metal`, `ph_2d`, and `ph_1d`, from GPU and from CPU `pw.x`/`ph.x` results | Agree with QE's benchmarks within the test-suite tolerances (interpolated and molecular frequencies 2 cm⁻¹); `ph_metal` dispersion and phonon DOS files from the two chains agree to 1e-3 cm⁻¹ |

The other nine EPW suites (`epw_2D`, `epw_hall`, `epw_mob_ibte`,
`epw_mob_ibte_sym`, `epw_mob_polar`, `epw_plrn`, `epw_qdpt`, `epw_super`,
`epw_wfpt`) were not run. The CPU build is not reproducible bit for bit even
from the same source directory: two clean builds differed in 39 of 1,136
object files (in the one inspected, by a swapped pair of registers), and
`epw.x` from the second gave the same `epw_base` results.

## Module-stack isolation from matsim-agents Python

Do not mix this QE toolchain with the matsim-agents Python/ML environment in
the same shell. The launcher resets and reloads modules; couple QE jobs to
other workflow steps through files until a Lux runtime path is integrated.
The telemetry helper runs with the compute nodes' system Python 3.9.

## References

- [OLCF Lux User Guide](https://docs.olcf.ornl.gov/systems/lux_user_guide.html)
- [Quantum ESPRESSO documentation](https://www.quantum-espresso.org/documentation/)
- [HPC platform status](hpc-platforms.md)
