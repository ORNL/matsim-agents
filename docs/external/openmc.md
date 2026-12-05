# OpenMC transport, activation and transmutation

OpenMC (MIT licence) solves the transmutation and decay equations with `openmc.deplete`. Unlike
FISPACT-II it is open source, so it can be cloned, built and run here. It is not a drop-in
replacement: it reports atoms per nuclide, and the activity and decay heat follow from the
depletion chain's decay data. It reports **no uncertainties and no shutdown dose rate**, so the
evidence it produces omits both.

## Neutron transport spectrum

The existing SPECTRA-PKA `flux.file` or `flux.spectrum_file` accepts a spectrum supplied
directly by the user. Alternatively, `matsim-agents external openmc spectrum` runs
fixed-source OpenMC transport and writes `neutron-spectrum.json`, which can be used as
`flux.spectrum_file` in the SPECTRA-PKA campaign. The result is **unvalidated**; an alloy
composition by itself does not determine the reactor spectrum.

For example, the following is an **illustrative finite slab in vacuum**, not a reactor model
or a recommended irradiation condition. Supply actual dimensions, material, source, energy bins,
source strength and data:

```yaml
model:
  kind: slab
  composition: {Fe: 1.0}
  density_g_cm3: 7.8
  dimensions_cm: [4, 4, 4]
  domain_dimensions_cm: [10, 10, 10]
  source_position_cm: [0, 0, -3]
  source_direction: [0, 0, 1]
  source_energy_eV: 14100000
cross_sections: /path/to/cross_sections.xml
executable: /path/to/openmc
energy_boundaries_eV: [0.00001, 1000000, 10000000, 20000000]
source_rate_per_s: 1.0e+10
particles: 10000
batches: 20
seed: 123
identity: illustrative-slab
```

```bash
matsim-agents external openmc spectrum -c transport.yaml --output-dir runs/transport
matsim-agents external openmc spectrum -c transport.yaml --output-dir runs/transport --execute
```

The first command validates the configuration without running OpenMC. The second needs an
installed OpenMC Python package and executable, and requires a new or empty output directory.
The source is a monoenergetic, monodirectional point source; vacuum surrounds the finite
rectangular sample. Its flux is a volume average over the sample, not the flux at a reactor
first wall.

For a supplied reactor model, replace the `model` block with:

```yaml
model:
  kind: model
  geometry: /path/to/geometry.xml
  materials: /path/to/materials.xml
  settings: /path/to/settings.xml
  tally_cell_id: 1
  volume_cm3: 100.0
  composition: {Fe: 1.0}
```

The model must have fixed-source mode and explicit independent neutron sources. The tally cell
must be directly filled by a material whose **elemental atom fractions** match the declared
composition; isotopic abundances and density are taken from the model. The supplied volume must be the total volume represented by that
cell tally, including repeated cell instances. The model's existing tallies are not run.
External geometry/source dependencies are not supported. The input XML, cross-section index,
used neutron and thermal data, executable and statepoint are hashed.

For either model, a cell-and-energy neutron track-length tally is multiplied by the declared
source particles per second and divided by the tally volume. The JSON stores integrated
`n/cm2/s` per energy group and per-group Monte Carlo standard deviations. Confirm the source
normalization, energy coverage, tally volume, isotope composition and statistical precision
before using it. Zero sampled bins are not proof of zero physical flux. The current
SPECTRA-PKA interface does not propagate transport uncertainty. When staging the generated JSON,
SPECTRA-PKA checks its composition and isotope fractions against the campaign's channels.
By default the slab uses OpenMC's natural abundances, which can include isotopes the campaign's
abundance source lacks (for example Ta-180 at 0.012 %). Declare the isotopics once with
`model.isotope_overrides` (element -> mass number -> fraction, summing to 1, e.g.
`isotope_overrides: {Ta: {181: 1.0}}`) and give the same `isotope_overrides` in the SPECTRA-PKA
campaign; the guard stays strict and rejects any remaining mismatch.

### Layered slab (`kind: layered_slab`)

For first-wall or blanket spectra, a planar stack of layers replaces the single block. Layers run along +z from the wall at
z = 0; a plane isotropic source sits in a vacuum gap in front (`source_gap_cm`), the lateral faces are reflective and the back face is
vacuum. Each layer lists one or more `components` (composition by `ao` or `wo` fractions, optional `isotope_overrides`, `density_g_cm3`,
`volume_fraction`), mixed by volume. The flux is tallied in `tally_layer`, which must be a single component so its composition
and isotopics can be checked against the PKA campaign. The provenance carries `tally_composition` for that check. Normalise by setting
`source_rate_per_s`; for a plane source adjacent to the wall, a wall flux J (n/cm2/s) needs 2 x J x lateral area. See the W-alloy
campaign's `config/radiation-transport-lux.yaml` for a worked D-T first-wall example.
The integrated cascade runner can invoke both stages automatically with `pka.nuclear`; see
[the integrated workflow status](../radiation-damage-status.md). That path needs an explicit
dispatch and currently runs SPECTRA-PKA locally, not through its standalone Slurm interface.

## Status

| Part | State |
|---|---|
| Inventory model and evidence converters (`backends/external/openmc_activation/inventory.py`) | written; `tests/test_openmc_inventory.py` covers it with a synthetic inventory (10 tests, pass) |
| `deployments/frontier/setup/build-openmc-frontier.sh` (wraps `deployments/common/setup/build-openmc.sh` and `openmc-smoke.py`) | run end to end on a Frontier login node from an empty `src/` and `venv/` (data reused from an earlier run, so the download step was not repeated): v0.15.3, serial, GCC 12.3, Cray HDF5 1.14.3.9; smoke test PASS |
| Co-59 activation against the analytic Co-60 inventory | run once on a Frontier login node (v0.15.3, ENDF/B-VIII.0): 1.522e12 atoms against 1.524e12 analytic, 0.15 % apart, PASS. This checks the solver bookkeeping only (see section 3) |
| `run_activation` (`openmc_activation/runner.py`) writes an inventory from a material and a flux | run once on a Frontier login node for Fe (30 d at 1e14 n/cm2/s, two groups); Fe-55 matched a hand calculation from the same collapsed cross sections to four digits. Input checks are tested without OpenMC (`tests/test_openmc_runner.py`); `tests/integration/test_openmc_activation.py` runs Co-59 through it (4 tests, passed on a login node in the OpenMC venv; skipped elsewhere). Not run on a compute node yet |

## 1. Clone, install and build

Run on a login node (compute nodes have no internet). No allocation is needed.

### Frontier

```bash
bash deployments/frontier/setup/build-openmc-frontier.sh
```

Everything lands under `.hpc-build/frontier/openmc/` (Git-ignored):

| Path | Content |
|---|---|
| `src/` | OpenMC clone and C++ build |
| `venv/` | own Python venv, so the main `.venv` is not touched |
| `data/` | cross sections, depletion chain, `openmc-build-record.txt` |
| `activate.sh` | activates the venv and sets the data and library variables for jobs |

The wrapper pins the Cray GCC 12.3 compilers (the system g++ 7.5 cannot build OpenMC) and HDF5 1.14.3.9, sets the runtime library path, `PIP_CERT` and `XALT_EXECUTABLE_TRACKING=no`, then calls the common script. Set `OPENMC_DATA_DIR` to reuse an existing 3.4 GB data directory. The venv holds only OpenMC and its dependencies; to run the tests in it, add the project with `pip install -e .` after activating `activate.sh`.

### Lux

`deployments/lux/setup/build-openmc-lux.sh` mirrors the Frontier wrapper: it confines everything to
`.hpc-build/lux/openmc/` (`src/`, `venv/`, `data/`, `activate.sh`) and calls the common script with the Lux GCC 14.4.0
toolchain (`/sw/lux/gcc/14.4.0/bin`) when present. Set `OPENMC_BASE_PYTHON` (Python >= 3.11).

**HDF5 must be serial.** The Lux `hdf5/1.14.6` module is built with MPI, and OpenMC stops at configure
("Parallel HDF5 was detected, but MPI was not enabled"). Leave `OPENMC_HDF5_ROOT` unset and the wrapper installs a serial
HDF5 1.14 from conda-forge into `.hpc-build/lux/hdf5-serial` (`LUX_CONDA` overrides the conda found under
`/sw/lux/miniforge3`); a prefix you pass is rejected if it is parallel.

Validated on a Lux login node (2026-12-04): OpenMC 0.15.3, GCC 14.4.0, Python 3.11, ENDF/B-VIII.0 data; the Co-59
activation check passed (relative error 1.5e-3, tolerance 1e-2). Not run on a compute node.

**DAGMC (opt-in).** The default build stays serial without DAGMC. `OPENMC_USE_DAGMC=1` adds CAD (DAGMC `.h5m`)
geometry support. It installs every extra library from conda-forge into `.hpc-build/lux/dagmc`: `dagmc=3.2.4` nompi,
`moab=5.7` nompi, `hdf5=1.14` nompi and `eigen`, which DAGMC's CMake config needs. OpenMC, MOAB and DAGMC then share
that single HDF5, so a different `OPENMC_HDF5_ROOT` is rejected. OpenMC is built in a separate `src/build-dagmc` and
installed into its own `.hpc-build/lux/openmc-dagmc/` (`venv/`, `activate.sh`, `openmc-build-record.txt`), because the
Python package carries its own `libopenmc.so`; the default `openmc/` environment is not touched. That `activate.sh`
also puts the `openmc` executable on `PATH`, which `Model.run` needs. The record adds the installed dagmc, moab, hdf5
and eigen versions. After the Co-59 check, the wrapper runs `deployments/common/setup/openmc-dagmc-smoke.py` on OpenMC's
regression DAGMC model: an eigenvalue run, and a 14.1 MeV fixed-source run that tallies the group flux in a DAGMC cell.
`LUX_BUILD_ROOT` moves the whole tree (default `.hpc-build/lux` in the checkout).

```bash
OPENMC_USE_DAGMC=1 OPENMC_BASE_PYTHON=.venv/bin/python bash deployments/lux/setup/build-openmc-lux.sh
source .hpc-build/lux/openmc-dagmc/activate.sh
```

Validated on a Lux login node (2026-12-04): dagmc 3.2.4, moab 5.7.0, hdf5 1.14.6 and eigen 3.4.0, with the same data.
k = 0.95809 +/- 0.00016 (5 batches x 200 particles; the regression reference of 1.083 used other data), and the
DAGMC-cell flux was finite and non-zero in every group. Both checks passed. Not run on a compute node.

**Reproducibility record (DAGMC build).** Everything the build depends on is pinned or recorded:

- *Libraries.* The conda-forge solve moves over time, so the wrapper writes the exact prefix
  (`conda list --explicit --md5`) to `.hpc-build/lux/openmc-dagmc/dagmc-conda-explicit.txt` and records its SHA-256.
  Rebuild the same libraries with `OPENMC_DAGMC_LOCKFILE=<that file>` (the prefix is created from it, not re-solved).
  The record also lists the transitive `double-down` (1.1.0) and `embree` (4.4.1), plus the Python and GCC used.
- *Nuclear data.* The publisher gives no checksums, so the installer checks size and then SHA-256 of `chain_endfb80_pwr.xml`
  (`98bf49c9...e87e`) and `cross_sections.xml` (`ba7f6d5a...f489`), the values of the validated build. A mismatch stops the
  build; `OPENMC_CHAIN_SHA256` / `OPENMC_XS_XML_SHA256` set other expected values, `OPENMC_SKIP_DATA_HASH=1` disables it.
- *Smoke test.* The record ends with `dagmc_smoke=PASS` (log in `dagmc-smoke.log`), `skipped` or `not-run`. A missing
  regression model prints a warning instead of passing silently, and a failing smoke test fails the build.
- *Studio wrapper.* `ai4science-studio` campaigns/w-alloy-lux/deployments-lux/setup/build-openmc-lux.sh only execs this
  script, so there is one installer.

The validated Lux install used Python 3.13 (not the 3.11 of the first Lux build above). The CAD-to-DAGMC conversion
tooling (gmsh, `cad_to_dagmc`) is **not** installed: a reactor `.h5m` has to be produced elsewhere and no such model
exists yet, so no 3D reactor spectrum has been computed with this build.

### Other systems

```bash
source .venv/bin/activate      # Python >= 3.11
export OPENMC_HDF5_ROOT=/path/to/hdf5
bash deployments/common/setup/build-openmc.sh
```

The common script is idempotent and defaults to `.hpc-build/openmc/` instead. It:

1. clones `openmc-dev/openmc` at `v0.15.3` with its vendored submodules into `OPENMC_DIR`
   (Git-ignored), and refuses a checkout at another tag;
2. installs the OpenMC dependencies and the Python package (`pip install --no-deps`);
3. builds `libopenmc.so` serially (no MPI, no OpenMP, no libMesh; DAGMC only when `OPENMC_USE_DAGMC=1`
   and `OPENMC_DAGMC_ROOT` are set) and copies it to
   `openmc/lib/` in the active environment, because the Python package ships without it;
4. downloads the ENDF/B-VIII.0 HDF5 library (3.4 GB) and the thermal-spectrum depletion chain
   (27.5 MB) to `OPENMC_DATA_DIR`, checking sizes;
5. writes `openmc-build-record.txt` (tag, commit, compiler, SHA-256 of the library, chain and
   `cross_sections.xml`);
6. runs `deployments/common/setup/openmc-smoke.py` (see section 3).

v0.15.3 is used because v0.16.0 needs Python >= 3.12. Set `OPENMC_TAG` to change it.

| Variable | Default |
|---|---|
| `OPENMC_DIR` | `.hpc-build/openmc/src` (Frontier wrapper: `.hpc-build/frontier/openmc/src`) |
| `OPENMC_DATA_DIR` | `.hpc-build/openmc/data` (Frontier wrapper: `.hpc-build/frontier/openmc/data`); point it at a shared cache outside Git for several users |
| `OPENMC_HDF5_ROOT` | `$HDF5_ROOT`, else `$HDF5_DIR` |
| `OPENMC_CXX`, `OPENMC_CC` | `g++`, `gcc` from `PATH` |
| `OPENMC_JOBS` | 8 |
| `OPENMC_SKIP_DATA=1`, `OPENMC_SKIP_SMOKE=1` | off |
| `OPENMC_RUNTIME_LIBS` | extra `LD_LIBRARY_PATH` entries for the smoke test |

The data come from the OpenMC team's downloads (<https://openmc.org/data/>), hosted on
`anl.box.com`. The publisher gives no checksums, so the recorded hashes are local and are not a
verification.

## 2. Environment

On Frontier, `source .hpc-build/frontier/openmc/activate.sh` sets all of the following. Elsewhere, set the data variables by hand:

```bash
export OPENMC_CROSS_SECTIONS=<data>/endfb-viii.0-hdf5/cross_sections.xml
export OPENMC_CHAIN_FILE=<data>/chain_endfb80_pwr.xml
```

Importing `openmc.deplete` on Frontier also needs these libraries on `LD_LIBRARY_PATH`
(otherwise `libhdf5` or `mpi4py` fails to load):

```bash
export LD_LIBRARY_PATH=/opt/cray/pe/hdf5/1.14.3.9/gnu/12.3/lib:/opt/cray/pe/gcc-native/12/snos/lib64:/opt/cray/pe/mpich/9.1.0/ofi/crayclang/20.0/lib:$LD_LIBRARY_PATH
export XALT_EXECUTABLE_TRACKING=no
```

Check it:

```bash
python -c "import openmc, openmc.deplete as d; print(openmc.__version__, hasattr(d, 'IndependentOperator'))"
```

The expected output is `0.15.3 True`.

## 3. Run

The wrapper's clean-room run printed Co-60+Co-60m 1.522080e+12 atoms against 1.524363e+12 analytic (relative error 1.498e-03).

The smoke test depletes cobalt-59 with `IndependentOperator` (one-group cross sections from
`MicroXS.from_multigroup_flux`, `source-rate` normalisation) at a flux low enough that burn-up
is negligible. It compares the Co-60 plus Co-60m atom count with $N_{59}\,\sigma\,\phi\,t$ and
fails if they differ by more than 1 %.

```bash
python deployments/common/setup/openmc-smoke.py
```

It exits 0 on `PASS`, 1 on a mismatch and 2 when the data variables are unset. It runs on one
core on a login node.

What the test does not show: the single group is flat in energy over 1e-5 eV to 20 MeV, so the
collapsed Co-59 (n,gamma) cross section is 0.00194 b, far from the thermal value (about 37 b).
The analytic value uses that same cross section, so the test validates depletion, decay and
unit handling, not the cross-section data or a realistic spectrum. The 0.15 % residual is
unexplained; it is well inside the 1 % tolerance but has not been traced. Use a spectrum that
matches your irradiation field for real work.

## 4. Use in matsim-agents

Run the Fe example (needs the environment from section 2, a few minutes on a login node):

```bash
PYTHONPATH=src python examples/external/openmc_activation.py outputs/openmc_fe
```

It calls `run_activation`, which collapses the supplied group flux to one group, depletes the
material, cools it, and writes `inventory.json`, `depletion_results.h5` and `run_spec.json` with
SHA-256 hashes of the inputs and outputs. The example's flux is a placeholder, not a reactor or
fusion spectrum. Pass `nuclides=[...]` to limit the collapsed cross sections to the nuclides you
care about; with `None` OpenMC collapses every chain nuclide that has data, which is slower.

`backends/external/openmc_activation/inventory.py` turns a stored inventory into the same
`ExternalNuclearEvidence` the FISPACT-II readers produce, so downstream code is unchanged:

```python
from matsim_agents.backends.external.openmc_activation.inventory import (
    read_inventory, to_activation_evidence, to_transmutation_evidence,
)

inv = read_inventory("outputs/openmc_fe/inventory.json")
activation = to_activation_evidence(
    inv, cooling_time_s=86400.0, material_id="Co", irradiation_scenario_id="flux-1e11"
)
helium = to_transmutation_evidence(
    inv, cooling_time_s=0.0, material_id="Co", irradiation_scenario_id="flux-1e11"
)
```

- Activation evidence has `specific_activity` (Bq/kg) and `decay_heat` (W/kg). The shutdown dose
  rate is omitted, never set to zero.
- Transmutation evidence has `concentration_appm` for the chosen elements (default H and He),
  per atom of the initial material. Metastable states fold into their ground state.
- The inventory carries the SHA-256 of its inputs and outputs, the OpenMC version, the library
  name and the one-group flux, so the evidence is traceable.

## Limits that apply to every result

- One-group cross sections collapse the whole spectrum at one temperature. They are as good as
  the spectrum you supply; a thermal-spectrum chain (the one downloaded) has capture branching
  ratios averaged for a thermal reactor, so it is not suited to a fusion or fast spectrum.
  Fast-spectrum chains are listed on the OpenMC data page.
- Cross sections are fixed for the whole run, so self-shielding and burn-up of the
  cross-section spectrum are not modelled.
- Gas production relies on the chain's reaction list. Check that the (n,p) and (n,alpha)
  reactions you care about are present before trusting a helium or hydrogen number.
- There are no uncertainties. Do not quote an error bar for an OpenMC activation result.
- The Fe run limited the collapsed nuclides to Fe-54 to Fe-58, so activation of impurities and
  of daughters that need their own cross sections (for example Mn-55 or Cr-52 capture) is not
  in the result. The Fe-55 hand check shares the runner's cross sections, so it tests
  bookkeeping, not the nuclear data. The hydrogen and helium appm from that run were not
  compared with any reference.

For a transported D-T fusion first-wall spectrum (generic EU-DEMO-class sector, CAD + DAGMC), see [fusion-neutronics-model.md](fusion-neutronics-model.md).
