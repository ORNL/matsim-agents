# Radiation-damage extension: implementation status

This page separates what is implemented and unit-tested from what is scientifically established.
Nothing here is numerically validated: no production DFT or MLIP result, no validated SPECTRA-PKA
result (one software smoke run only), and no kinetic prediction exists. Unit tests establish software behaviour only.

## Pure-W integrated workflow smoke test

The [pure-W example](../examples/radiation_damage/integrated_w_eam4_demo.yaml) uses the
[Marinica et al. 2013 EAM4 potential](https://doi.org/10.1088/0953-8984/25/39/395502),
developed for radiation defects and dislocations in tungsten. The
[NIST entry](https://www.ctcms.nist.gov/potentials/entry/2013--Marinica-M-C-Ventelon-L-Gilbert-M-R-et-al--W-4/)
identifies the distributed `w_eam4.fs` as the EAM4 parameter set and says the author
permitted NIST to post it. The file is not bundled here; that permission is not a general
redistribution license. Its SHA-256 is
`f7347150e02cae5def044eab6a0044cfb08603a951e9e1c5dd692b6ce2f2874e`.
It covers W only, not W alloys or gas species. ASE reads the original EAM/FS file without
an added ZBL correction; the collision-region behavior has not been qualified.

To reproduce from the repository root, copy the example to a work directory and download
the original alongside it:

```bash
mkdir -p w-eam4-demo
cp examples/radiation_damage/integrated_w_eam4_demo.yaml w-eam4-demo/
curl -fL 'https://www.ctcms.nist.gov/potentials/Download/2013--Marinica-M-C-Ventelon-L-Gilbert-M-R-et-al--W-4/1/w_eam4.fs' -o w-eam4-demo/w_eam4.fs
sha256sum w-eam4-demo/w_eam4.fs
matsim-agents run w-eam4-demo/integrated_w_eam4_demo.yaml --runs-dir w-eam4-demo/runs --dispatch
```

The loader checks the hash and elemental coverage before running. Task records carry a
configuration fingerprint so incompatible cached tasks are refused. The report links to
the evidence ledger and hypothesis revision; the potential hash is in the ledger's method
record. All executions of this integration are exploratory; production is refused even
when a supplied qualification record claims the necessary level.

A real-file software smoke run completed through the generic runner: two 54-atom, 10 eV
recoils, three phases of 0.1 fs each, with the gate `UNASSESSED` and the stopping budget
exhausted. Both passed the implemented numerical and boundary checks and produced zero
detected Frenkel pairs. These tiny, unequilibrated, imposed-recoil runs have no electronic
stopping and are far too short to establish a surviving-defect yield or validate a
potential, boundary condition, ensemble or cascade prediction. A passing heuristic is
not independent scientific qualification. A fusion-spectrum source and production readiness
remain unestablished.

The exploratory cascade runner also accepts `potential.backend: mlip` with an `mlip` block.
Its `checkpoint` must equal the configured MLIP's model identifier. Declare whether the model
has native short-range repulsion using `native_short_range`; additive `zbl` additionally needs
`short_range_justification` and is refused for a model declaring native repulsion. Local model
files are hashed for restart and provenance. This is not a cascade qualification, and does not
by itself enable active learning.

On GPU, independent MLIP cascade tasks use up to `MATSIM_CASCADE_WORKERS=8` visible devices by
default (one process and one loaded calculator per GPU); set it to `1` for serial execution or to
another available worker count. Results are returned in task order and the adaptive stopping
budget is applied to completed batches, so the ensemble remains reproducible from the fixed task
seeds. One process is used on CPU. Each worker reuses a one-angstrom neighbour-list skin for the
HydraGNN and additive-ZBL graphs; this is exact between rebuilds while each atom moves at most
half the skin. `MATSIM_MLIP_NEIGHBOUR_SKIN_A=0` restores a fresh graph search on every force call.

The integrated runner can alternatively read a saved JSON `DisplacementSpectrum` through
`pka.spectrum_file` instead of `pka.energy_eV`. The JSON has a `channel` (`elastic` or
`inelastic`) and a `spectrum` containing the structured `PKASpectrum` contract. The channel
must be established by the source, not guessed: each species must identify the same explicit
parent and recoil isotope, and the scenario composition must match the simulated cell.
The global SPECTRA-PKA spectrum omits parent and channel information, so it is refused rather
than automatically labelled elastic. This saved-spectrum path does not launch nuclear software.
The source hash, channel and sampled events are recorded; a changed file prevents task reuse.
Sampling uses elemental masses and assigns sites by element, not isotope. Recoils are placed
on a matching element in the central 40% of each cell axis, outside the thermostatted shell;
if no such site exists the run fails rather than changing the spectrum. Spectrum-based runs
created before central-site placement must start in a new directory. Excluding unstable or
boundary-contaminated trajectories may bias spectrum-averaged statistics. This path is
exploratory, and its source declaration is not independently validated.

Alternatively, `pka.nuclear` prepares a reaction-resolved spectrum automatically:

```yaml
pka:
  temperature_K: 300
  direction: iso
  nuclear:
    spectra_pka_config: spectra-pka.yaml
    openmc_config: transport.yaml  # omit to use the flux in spectra-pka.yaml
    emission_offset_A: 1.0       # illustrative only; justify for the chosen system
    emission_justification: illustrative independent-product placement
```

Paths are relative to the cascade config. For a supplied spectrum, configure `campaign.flux`
in the SPECTRA-PKA file. For OpenMC, `campaign.flux` can be omitted: the generated tally
replaces it. Set `do_mtd_sums: false`, `do_global_sums: true`, and local SPECTRA-PKA execution.
`matsim-agents run CONFIG` only previews the nuclear stage;
`matsim-agents resume RUN_ID --dispatch` launches it and cascades. Existing separate DFT and
NEB approval requirements still apply. OpenMC requires its Python package, executable and
nuclear data in the runtime environment.

The runner records a nuclear report, raw outputs and restart hashes. Changed inputs or preserved
artifacts are refused on resume. Unknown or unsupported products and known potential-coverage
gaps are reported and make the run partial; if no products remain, no cascades are launched.
Inclusive or overlapping matrices are not summed, and the report's excluded block rates must
not be added indiscriminately. MLIP element coverage may be unknown rather than verified.
For emitted H/He, an explicit positive offset and justification are required. The ion is
placed separately from its parent along its sampled direction; daughter and emitted-ion
cascades are independent, uncorrelated approximations. They do not reconstruct a full nuclear
event. Elemental average masses, not isotope masses, are used. OpenMC flux uncertainty,
reaction-product correlations, and cascade model error are not propagated. None of these
calculations is scientifically qualified.

For optional supplementary rare-bin coverage, set
`spectrum_coverage.coverage_cascades` to a positive maximum number of extra cascades.
After the rate-sampled ensemble, the runner targets positive-rate bins not represented by
a stable, boundary-clean trajectory, rarest first. A failed or boundary-contaminated
targeted run does not cover its bin and may be retried within the budget; the report lists
bins still uncovered. When `cascade_sources` is configured, coverage instead targets the
requested minimum number of usable realizations per bin. These targeted
runs are excluded from the ensemble statistics. Both sets of runs retain reference and
final geometries and Wigner-Seitz assignments, with checksums verified on restart. The
geometries are unqualified and may contain thermal or ambiguous assignments.

For rate-weighted coverage, set `spectrum_coverage.strategy: rate_first` and optionally
`max_failed_attempts_per_bin` (default 2). The highest-rate bins needing usable realizations
are tried first; after the failure limit the scheduler moves on. The report records failures
and uncovered bins. The default `legacy` strategy preserves the original rarest-first behavior.
With rate-first coverage or species sources, the generic runner marks a source with excluded
rates as partial. No strategy makes uncovered rates disappear from source uncertainty or
qualification.

The optional `step_controls` block sets `max_displacement_A`, `dt_min_fs`, `dt_max_fs`, and
`max_steps` separately for `ballistic`, `thermal_spike`, and `cooling`. All three phases
must be supplied. A smaller time-step floor can permit high-energy recoils to satisfy the
displacement criterion but may require many more steps; hitting the floor while violating
the criterion still marks the trajectory unstable. These controls are fingerprinted for
restart and are numerical settings, not physical validation or a substitute for electronic
stopping, a qualified potential, or a sufficiently large cell.

Optional `cascade_sources` derives per-energy-bin yields from all stable, boundary-clean
cascades, including zero-defect and supplementary targeted runs—not just selected DFT
candidates. Configure `observables` (`vacancies`, `interstitials`, or `frenkel_pairs`),
`minimum_bin_realizations` (at least two), `on_uncovered` (`error` or `exclude`), and
`spectrum_relative_sigma`. The spectrum must provide a per-target-atom-per-second rate basis.
The report includes bin estimates, source uncertainty and the excluded rate fraction. It
refuses multiple isotope spectra for the same element on the legacy element-only path;
reaction-resolved yields instead match each parent/reaction/product spectrum separately.
Excluding bad cascades and
adaptive stopping can bias yields or intervals; no model error is propagated.

An optional `cluster_sources` mapping can turn a reported observable into the existing
cluster-dynamics source contract. Each mapping supplies a matching unit-defect `state`,
`n_target_atoms`, and `reservoir`. Frenkel-pair counts cannot be mapped to a paired cluster
state by themselves because the count does not establish a bound pair. This prepares a source;
it does not run cluster dynamics, and the cluster-source contract does not carry the yield uncertainty.
Unit-defect mappings are refused if a contributing cascade contains a cluster of that defect
type; the underlying cluster assignment uses the cascade-analysis cutoff.
Species-free interstitial mappings are unavailable for spectra with gas or element-changing
transmutation products unless explicit species mappings are supplied. Gas-containing pair
classes are not mapped to species-free pair states. The affected source and kinetics are
reported partial rather than treating gas as a host interstitial.

For exploratory species-aware sources, configure `species_interstitial_sources` and
`species_substitutional_sources` under `cascade_sources`. For example, in a host without
He or Cr, mappings may contain:

```yaml
species_interstitial_sources:
  He:
    state: {n_vacancies: 0, n_helium: 1, n_hydrogen: 0, environment: interstitial}
    n_target_atoms: 1000
    reservoir: cascade
  Cr:
    state: {n_vacancies: 0, n_interstitials: 1, n_helium: 0, n_hydrogen: 0, solutes: {Cr: 1}, environment: interstitial}
    n_target_atoms: 1000
    reservoir: cascade
species_substitutional_sources:
  Cr:
    state: {n_vacancies: 0, n_helium: 0, n_hydrogen: 0, solutes: {Cr: 1}, environment: substitutional}
    n_target_atoms: 1000
    reservoir: cascade
```

Request the `interstitials` observable and include all mapped states in `cluster_kinetics.states`;
select all configured classes via `cluster_kinetics.species_source_classes`, for example
`[interstitial:He, interstitial:Cr, substitutional:Cr]`. Their target-atom counts must match
the other selected sources. Transmutation products require both interstitial and substitutional
mappings; an emitted ion that occupies a substitutional site also requires its substitutional
mapping. Mapped elements must be absent from the host composition: otherwise product and host
atoms cannot be separated by element. Ambiguous assignments, unmapped species, clustered
interstitials, and combination with geometric pair sources are refused. The raw interstitial
observable remains total; the mapped host-interstitial source excludes separately counted
species. Substitutional states do not track the displaced host inventory. These geometric
assignments and the kinetics (linear or mean-field) are unqualified; omitted spectrum rates make species kinetics
partial, and isotope identity and source covariance are not represented.

An optional `cascade_sources.pair_source` classifies multiple Wigner-Seitz pairs per cascade.
For example:

```yaml
pair_source:
  n_target_atoms: 1000
  reservoir: cascade
  justification: illustrative geometric classes, not evidence of binding
  classes:
    - name: near
      vacancy_element: Fe
      interstitial_element: Fe
      min_separation_A: 2.0
      max_separation_A: 4.0
```

Classes use half-open separation intervals and must not overlap for the same element pair.
These numbers are illustrative. Structures and Wigner-Seitz evidence are checked against
retained artifacts; ambiguous site assignments or classified members of larger like-defect
clusters are refused. The existing minimum-total-distance matching is geometric, can be
non-unique, and does not prove binding or common origin. Pairs outside the classes remain
unpaired for this model. Reports retain total defect yields but subtract every classified pair
once from each configured unit-vacancy and unit-interstitial source. Pair-class estimates use
all eligible cascades in each covered spectrum bin, not only AL-selected paths.

Optional `defect_discovery` connects these structures to resumable active-learning
iterations. It requires `spectrum_coverage` and an `active_learning_config_file` (relative
paths are resolved against the cascade config). Set `max_dft_candidates`, `rare_bin_quota`,
`high_damage_quota`, `max_neb_preparations`, `magnetic_survey`, `magnetic_nn_cutoff_A`, and
`neb` (QE NEB settings, illustrated by the `qe` block in [the NEB example](../examples/radiation_damage/neb_vacancy_hop.example.yaml)). The
rare-bin and high-damage quotas must each be positive and together leave at least one
uncertainty slot. The AL config must use QE, resumable iterations, a non-random
uncertainty strategy and `min_uncertainty_eV_per_A: 0`. Its `n_select` is a geometry
budget and must cover those slots. Its `max_dft_calculations` is a hard attempt budget,
including failed and interrupted attempts, and must cover all magnetic states for every
reserved geometry. Increase it in advance if retries are needed. Training references must
be supplied as a precomputed manifest: automatic elemental-reference DFT is refused here
because it is not counted by this campaign's attempt budget.

For multiple iterations, `promoted_cascade` must explicitly declare `native_short_range`
and `short_range` (`none` or `zbl`); additive ZBL also requires
`short_range_justification`. Later rounds use the promoted AL model for cascades; if no model
has been promoted they retain the initial cascade potential. If a later promotion is refused,
the last promoted model remains in use. Each round has separate cascade files and seed streams,
while DFT attempts and the hard budget are shared across the campaign. A round stops before
running cascades when the remaining attempt budget cannot cover the required selection quotas
and their magnetic states. Promotion retains the existing training and comparison gates.

The pipeline excludes unstable or boundary-contaminated cascades, ambiguous Wigner-Seitz
assignments and structures without observed defects. It first reserves the rarest represented
bins, then the largest observed defect counts, and selects remaining slots by AL uncertainty.
The rare and damage reservations intentionally override the normal acquisition diversity
filter; uncertainty must actually be available for the remaining slots. Rate-sampled
trajectories are not weighted a second time. Targeted coverage trajectories and selected
structures are never used as an unbiased spectrum average. `discovery.json` records
unselected represented bins and reasons for rejected structures.

`magnetic_survey.elements` supplies per-element `moment_muB` and
`qe_starting_magnetization`; `magnetic_nn_cutoff_A` defines the parent nearest-neighbour
graph. A structure containing a surveyed element is labelled from nonmagnetic,
ferromagnetic and two-sublattice antiferromagnetic starting states. If the parent graph
cannot support that AFM initialization, the calculation fails explicitly. Only the lowest
energy state is added to the dataset, and only after all three states converge; all attempts
and their magnetic identities remain archived. This is a collinear starting-state survey,
not proof of the magnetic ground state. With no surveyed element in the structure, only
the nonmagnetic state is run. Existing training, elemental-reference and promotion gates
still apply; enabling this handoff does not itself enable training.

The initial `matsim-agents run` prepares a preview and does not dispatch DFT. After review,
use `matsim-agents resume RUN_ID --dispatch --approved-by NAME` to run the approved
campaign. The approval is recorded against the campaign inputs and attempt budget and applies
to all its rounds; an interrupted run can be continued with `resume RUN_ID --dispatch`.
A dispatched run can also be started directly with both options.
Only unambiguous single Frenkel pairs whose interstitial and vacancy atom identities match
are proposed for direct recombination; other mechanisms are explicitly reported unsupported.
The NEB base config must be nonmagnetic (`nspin: 1` without starting magnetizations); the
survey supplies separate NM, FM and AFM paths with matching atom-ID-keyed starting
polarizations at both endpoints. These are initializations, not constraints on the converged
magnetic state. `max_neb_preparations` counts individual state paths; a geometry is skipped
unless its entire survey fits in the remaining budget. Preparation does not dispatch NEB.

An optional `defect_discovery.neb_execution` block enables the later checked stage:

```yaml
neb_execution:
  max_endpoint_checks: 12
  max_neb_attempts: 3
  mlip_fmax_eV_per_A: 0.02
  mlip_max_steps: 200
  qe_fmax_eV_per_A: 0.05
  neb_timeout_sec: 7200
```

These are illustrative limits, not convergence recommendations. After AL completes, the run
remains partial until NEB is separately approved with
`matsim-agents resume RUN_ID --dispatch --neb-approved-by NAME`. The previously recorded AL
approver remains separate; repeat the NEB approver when resuming this stage. Only AL-selected,
successfully prepared paths are eligible, and an incomplete discovery blocks this stage.
Each endpoint is relaxed with the latest promoted AL
model (or the incumbent if no model was promoted), then checked with a QE SCF using the path's
own electronic and magnetic settings. The relaxed geometry must retain the intended Frenkel
pair/recombination, and both endpoint force checks must pass. A failed state is reported without
preventing other passing states from running. MLIP convergence and QE single-point checks are
not QE endpoint relaxation or numerical qualification.

The endpoint-check and NEB attempt caps are separate from AL's DFT budget. Failed and interrupted
attempts count; completed work is reused only after checking recorded artifact hashes. Approval
is bound to the selected paths, model, input files, execution settings and limits. NEB output is
at most `converged_unqualified`: image count, supercell, saddle and magnetic-state sensitivity
still need assessment. No physically qualified barrier or defect yield is established here.

### Exploratory cluster kinetics

Optional `cluster_kinetics` runs the fixed-temperature cluster master equation using
explicitly mapped `cascade_sources.cluster_sources`. It is linear unless
`bimolecular_reactions` are configured (see below). For example, with a
vacancy source already configured for the `bulk` unit-vacancy state:

```yaml
cluster_kinetics:
  source_round: 0
  states:
    - {n_vacancies: 1, n_interstitials: 0, n_helium: 0, n_hydrogen: 0, environment: bulk}
  source_observables: [vacancies]
  initial_populations: {}
  duration_s: 100
  sinks:
    - {state_key: "V1He0H0@bulk", rate_per_s: 0.01, sink: surface, basis: illustrative}
```

The source mapping must use the same state and target-atom count for every selected source.
Durations, initial populations, sinks, and any `reactions` are user-supplied; the numbers
above are illustrative, not physical recommendations. Reactions require explicit rate or
barrier evidence and pass the existing inventory and temperature checks. `source_round` is
required: `0` selects the initial cascade ensemble, and a positive value selects that completed
active-learning feedback round. `cascade_source_rounds` reports each round separately with its
potential identity and execution fingerprint; rounds are never pooled. A selected round that
has not completed or lacks the coverage required by `on_uncovered` leaves kinetics partial
without substituting another round. An explicit `exclude` policy can still omit uncovered bins,
and its excluded rate fraction is reported. A promotion after the last cascade round does not
itself create a source for the newly promoted model.

To use checked NEB evidence, add states for a single Frenkel pair and its recombined endpoint,
then add a mapping for each intended magnetic path:

```yaml
neb_mappings:
  - selection_index: 0
    magnetic_state: nonmagnetic
    initial_state_key: "V1He0H0I1@pair-nm"
    final_state_key: "V0He0H0@recombined"
    attempt_frequency_hz: 1.0e12
    prefactor_note: illustrative user-supplied frequency
```

`selection_index` is zero-based among unique candidates in the checked NEB report's `paths`,
including unprepared candidates; alternatively specify a `candidate_id` instead. Each mapped
path needs its own initial cluster state, so magnetic alternatives are not silently combined.
Its checked artifact hashes, pathway and barrier are verified before import. Missing or failed
mapped paths are reported and make kinetics partial; available paths still run. The recombined
state counts completed pair events, not the physical number of pristine lattice sites.

To inject geometric pair classes, set `pair_source_classes` to all configured class names and
provide one `neb_mappings` entry per class for **each** of `nonmagnetic`, `ferromagnetic`,
and `antiferromagnetic`. Each entry also supplies `pair_class` and a
`representative_justification`, and maps to its own pair state. For example, extend the
nonmagnetic mapping above with:

```yaml
pair_source_classes: [near]
neb_mappings:
  - selection_index: 0
    magnetic_state: nonmagnetic
    initial_state_key: "V1He0H0I1@pair-nm"
    final_state_key: "V0He0H0@recombined"
    attempt_frequency_hz: 1.0e12
    prefactor_note: illustrative user-supplied frequency
    pair_class: near
    representative_justification: illustrative, requires material-specific assessment
  # Also configure FM and AFM entries and their distinct initial states.
```

The original cascade geometry
of each representative must contain a single matching pair; checked NEB artifacts are verified
before its rate is used. The pair and recombined states cannot contain additional gas or solute
species. Pair-class source rates are injected separately into three independent
magnetic scenarios. Their populations are alternatives, **not** contributions to sum; no spin
population fractions are inferred. A missing, failed, or mismatched representative makes only
its scenario partial and is reported explicitly.

Separate vacancy and interstitial sources alone do not create a pair population. The geometric
classification and transfer of a representative barrier to every pair in its class are explicit
modelling assumptions, not proof of physical correlation or equivalence. Without
`bimolecular_reactions` the solver is linear and does not model concentration-dependent
association. Cascade-source uncertainty is not propagated in either case. Results remain
`exploratory_unqualified`, including when the solver reports `complete`.

Mean-field association between evolving populations (for example free vacancy-interstitial
recombination or He trapping at solutes) is enabled with `bimolecular_reactions`, per-state
`mobilities` and an `atomic_volume_m3` with its `atomic_volume_ref`; the volume holding the
counts is `atomic_volume_m3` times the source target-atom count. Each reaction needs its own
capture radius or tabulated coefficient and evidence reference; nothing is defaulted, and a
reaction may not join states of different magnetic scenarios. When these are present the
result also carries `model_form`: the linear solution, the relative deviation of each linear
final population from the mean-field one and whether the linear model populates states the
mean-field model leaves empty. Mean-field rates assume well-mixed, uncorrelated populations:
in-cascade correlated recombination, spatial gradients and surfaces are not described, and that
model-form error is itself not quantified. Channels nobody proposed are not discovered; the
standalone `kinetics cluster-dynamics` `channel_sensitivity` block only ranks removal of the
configured channels and addition of user-proposed candidates.

## Qualification levels

| Level | Meaning |
| --- | --- |
| `IMPLEMENTED_TESTED` | Code exists and passes synthetic unit tests. |
| `INPUT_BLOCKED` | Code exists but required external inputs are missing. |
| `EXTERNAL_UNVERIFIED` | Interface to external software; no real run made. |
| `EXTERNAL_SMOKE_RUN` | External software installed and run once end to end; output not validated. |
| `NOT_ESTABLISHED` | No scientific claim is made. |

## Items

| # | Item | Module | Level | Caveat |
| --- | --- | --- | --- | --- |
| 1 | W to Re/Os substitutional transmutation | `science/irradiation/transmutation.py` | `IMPLEMENTED_TESTED` | Counts are scenario inputs, not predicted compositions. |
| 2 | Time-dependent inventory ingestion | `science/irradiation/transmutation_source.py` | `IMPLEMENTED_TESTED` | Reads external inventories; does not compute them. |
| 3 | `V_n He_m H_p` complexes | `science/defects/gas.py` | `IMPLEMENTED_TESTED` | Geometry only; nothing relaxed. |
| 4 | Species, spin and MLIP capability gate | `science/structures/species_support.py` | `IMPLEMENTED_TESTED` | Re/Os/H/He are `MLIP_UNSUPPORTED` or undeclared. |
| 5 | Binding and insertion energy contracts | `science/defects/gas_energetics.py` | `IMPLEMENTED_TESTED` | No energies computed. |
| 6 | Mechanism registry and NEB preparation | `science/kinetics/gas_mechanisms.py` | `IMPLEMENTED_TESTED` | No barriers computed. |
| 7 | Cluster-dynamics bridge | `science/kinetics/cluster_dynamics.py`, `science/kinetics/mean_field.py` | `IMPLEMENTED_TESTED` | Linear master equation plus opt-in mean-field bimolecular rates (Smoluchowski `4 pi r (D_a + D_b)` or tabulated, BDF), a linear vs mean-field model-form comparison, a remove/add channel sensitivity and Monte Carlo over barriers, attempt frequency, temperature, diffusivity and capture radius. Tested on synthetic networks (closed-form hetero- and self-association, low-dose agreement with linear) only; no qualified mobility or capture radius is supplied. Bubble pressure, morphology and bursting rejected as future work; bubble kinetics `NOT_ESTABLISHED`. |
| 8 | Transfer-driven gas acquisition | `workflows/radiation/gas_transfer.py` | `IMPLEMENTED_TESTED` | Not shown to beat random selection on any real data. |
| 9 | 1,024-site QE campaign | `workflows/radiation/gas_supercells.py` | `IMPLEMENTED_TESTED` | Re/Os/H/He PSlibrary 1.0.0 PAW files are now in the Frontier cache, checksummed, with headers inspected (see `SOURCE.txt` there). The campaign cutoffs (100/1200 Ry, from the 54-site convergence scans) clear the PSlibrary recommended maxima (wfc 53.8 Ry for Os, rho 645 Ry for V), enforced by `backends/dft/pseudo_validation.py`, but are provisional and not shown converged. The convergence workflow (`workflows/numerical_convergence.py`, Frontier config `examples/qe_convergence/frontier_point_defects.yaml`) produced the scans recorded in `examples/fusion_bcc_1024/dft-parameterization.md`; all 7 protocols in `deployments/common/qe-protocols.yaml` remain `unqualified`. No QE run with them yet. Own dispatch, not `slurm_jobs`. |
| 10 | External SPECTRA-PKA adapter | `backends/external/spectra_pka/` | `EXTERNAL_SMOKE_RUN` | Built on Frontier; PKA data archive (`pkas.zip`) cached, extracted per campaign. One real run (W-182, upstream PWR test spectrum) gave `STRUCTURALLY_VALID`, after the `columns=` line and parser layout were fixed. Not validated against a reference. |
| 11 | PKA-informed ranking | `science/acquisition/pka_acquisition.py` | `IMPLEMENTED_TESTED` | Policy only; no per-PKA jobs. |
| 12 | Surviving-defect production | `science/irradiation/contracts.py` | `NOT_ESTABLISHED` | Default `NoCascadeModel`; a PKA is not a surviving defect. |
| 12a | Wigner-Seitz defect analysis, clustering, surviving-defect counts, weighted ensemble statistics (WP3.2, 3.5, 3.3 descriptors, 3.4 records, 3.6 bookkeeping, 3.9 source terms, 3.10 surrogate (synthetic data only), most of 3.7) | `science/defects/{wigner_seitz,survival,ensemble,contract_link,tracking,local_structure,records,source_terms}.py` | `IMPLEMENTED_TESTED` | Synthetic-structure and synthetic-sample tests only (counts agree with `science/defects/mapping.py`; interval coverage checked on simulated independent samples). No cascade data and no reference comparison, so the statistics describe nothing physical yet. Intervals assume independent realizations. `contract_link.py` maps an ensemble to `SurvivingDefects` and returns `ESTABLISHED` only with a stated cascade provenance and at least two realizations; it does not check that provenance, and `NoCascadeModel` stays the default. A known V2He2H1 complex and V1He_n cavities built by `science/defects/gas.py` are recovered on the host sublattice only: analysing the raw structure shows a gas atom in a vacancy as an antisite and no vacancy, so gas atoms must be removed before counting vacancies (not automated). That is the only WP3.11 known-complex check. `tracking.py` counts, peaks and persistence over a frame sequence of analyses (identity is the reference site or atom index, so a vacancy hop reads as one vanishing and one appearing; the persistence window has no default); it was tested only on constructed frame sequences, not on trajectory data, and does not decide which transients matter. `local_structure.py` gives per-atom coordination, centrosymmetry, fixed-cutoff common neighbour analysis (fcc, hcp, bcc, icosahedral, else `other`) and Voronoi volumes; it was tested on perfect fcc and bcc cells and a single bcc vacancy only. Cutoffs have no defaults, there is no polyhedral template matching or dislocation analysis, and it does not separate thermal disorder from real transformation. `records.py` emits one record per vacancy, interstitial atom and antisite (type, identities, position, species, environment within a stated cutoff, cluster membership, method, ambiguity counts, caller-supplied provenance) with geometric type labels; solute and gas tags come only from caller-supplied species lists, and transmutation-associated and extended defects are not assigned. Tested on constructed bcc W cells only. `source_terms.py` combines a `PKASpectrum` (per-target-atom-per-second basis required) with per-element, per-energy-bin yield estimates into a defects-per-atom-per-second rate with units, per-volume and per-dpa scalings, and a cluster-dynamics `SourceTerm`. Spectrum bins outside the yield bins are an error by default, or excluded or held at the nearest bin with the rate fraction reported; yield statistics are propagated, spectrum uncertainty only if the caller states one (independent per bin), and material or temperature agreement is recorded but not checked. Tested with constructed spectra and yields only. `workflows/radiation/cascade_surrogate.py` (3.10) fits a bootstrap ridge ensemble (existing `RidgeEnsemble` and `OODGate`) on cascade samples of one target, unit and potential, refuses out-of-distribution queries, reports error only on disjoint rows, and ranks candidate cascades by uncertainty per node-hour with a spread penalty. It is linear with no symmetry reduction, so it cannot represent channelling; the acquisition ranking is a policy not shown to beat random selection; it was tested on synthetic linear data only and no cascade data were used. Generation of cascade ensembles (3.8) and use on real cascade data are not done. Not validated. |
| 13 | MLIP NEB with uncertainty-gated QE NEB escalation | `workflows/active_learning/{neb_sampler,loop}.py`, `backends/dft/qe_neb_input.py` | `IMPLEMENTED_TESTED` | See the NEB escalation table below. `neb.x` and `pw.x` each ran once on a tiny Li cell (plumbing only); no physical barrier exists. |

## NEB escalation (WP2) tracker

| Task | Status | Evidence | Numerical validation |
| --- | --- | --- | --- |
| Escalation policy (`mlip_only`, `uncertainty_gated`, `always_dft_neb`) with DFT NEB budget ledger | Implemented | `tests/test_active_learning_neb_escalation.py` | None |
| Missing uncertainty never read as low | Implemented | Test with a huge limit and no uncertainty | None |
| Escalation record: policy, reason, MLIP id | Implemented | Unit tests | None |
| Restart refuses a path from a different MLIP (main and refinement stage) | Implemented | `tests/test_active_learning_neb_sampler.py` | None |
| NEB-image labels marked `dft_single_point`, `label_is_dft_mep=False` | Implemented | Unit test | None |
| QE `neb.x` launch and ingest on Frontier (cce 21.0.4, rocm/7.2.0) | Hardware smoke passed | Job 5998160 | Plumbing only; tiny Li cell, one image group |
| Al vacancy-hop NEB driver (`scripts/neb/physical_neb_vacancy.py`): vc-relax, endpoints, NEB | Resume job 6005029 converged (state `converged_unqualified`): forward barrier 0.675 eV, reverse 0.675 eV, 9 images; job 6005929 then ran the climbing-image stage (stage 3, `CI_scheme = auto`, image 5, 15 iterations, converged) and left the barrier unchanged at 0.675 eV, because image 5 was already the highest | Jobs 5998331, 5999575, 5999694, 6000142, 6005029, 6005929 | Single setting only (ecutwfc 30 Ry, ecutrho 240 Ry, 3x3x3 k-points on the supercell, degauss 0.02 Ry). Not tested for cutoff, k-points, supercell, image count or saddle refinement, and not compared with a reference, so it is a driver check, not a validated barrier. Endpoints relaxed in all runs. Causes: 5999575 failed at start because `-nimage 7` exceeded the 5 interior images of a 7-image path (now rejected by `QENebConfig`); 5999694 and 6000142 hit the driver timeout (3000 s in iteration 4; 6000 s in iteration 9, 9 images, 7 ranks, about 650 s per late iteration). In 6000142 the barrier estimate fell 1.16, 1.09, 0.80, 0.74, 0.73, 0.72, 0.69, 0.68 eV and the largest interior error 1.13 to 0.098 eV/A against a 0.05 threshold, so the path was still moving and no estimate is a result. The driver can now resume (`--resume`, `--max-continues`, `--skip-ci`); job 6005029 resumed 6000142 and converged. |

Limitations: a stored DFT NEB workflow directory is refused rather than reused, so no cross-model reuse
exists outside the sampler restart check. No converged physical barrier has been computed, nothing is
physically validated or scientifically qualified. WP1, WP3 and WP4 have software-level pieces only, all tested on constructed data and none run against reference data:
WP1 (`science/cascade/`, `workflows/radiation/cascade_candidates.py`) has recoil and ZBL helpers, evidence qualification, a candidate adapter with an out-of-distribution diagnostic, dynamics with drift measurement, boundary heuristics, a protocol with checkpoint and restart, and a LAMMPS external adapter (`backends/external/lammps`; Frontier module and self-built binaries checked against ASE EAM; MLIPs run in LAMMPS through the ML-IAP bridge, `docs/external/lammps.md` section 5: a 50 and a 200 eV recoil on a 108-atom EMT Cu cell, 200 steps at 0.2 fs, reproduces the ASE velocity-Verlet trajectory to 1e-7 A, serially and on 4 MPI ranks; this checks the bridge, not cascade physics, and no MACE or Fe cascade has been run in LAMMPS; the same 200 eV recoil with MACE, HydraGNN and UMA plus ZBL on 4 ranks matches ASE positions to 1e-7 A but fails the 1e-3 eV/atom drift limit at 0.2 fs for all three, and at 0.05 fs passes for MACE and UMA only, HydraGNN drifting 1.4e-3 eV/atom). WP3 (`science/defects/cascade_ensemble.py`) has ensemble statistics and constructed-data verification (3.8, 3.11), plus the earlier items. WP4 has `science/kinetics/event_library.py` and interstitial and solute states in `ClusterState` (4.1, 4.2), `science/kinetics/rate_construction.py` with a detailed-balance check against supplied free energies only (4.3, which also includes `harmonic_tst.py`), `science/defects/cascade_injection.py` and `science/defects/exposure_history.py` (4.4, piecewise-constant flux and temperature, linear flux scaling, no cascade overlap), and `workflows/radiation/transmutation_inventory.py` (4.5, chain declaration, product coverage, gas rates; nuclear-data uncertainty reported as unavailable; no hard-spectrum chain or inventory has been run). WP4.6 has no specification in the available plan text and is not done. Real-run status (no result is validated): Fe bcc cascades with MACE-MP-0 small plus an additive ZBL sensitivity (pair curves checked on a log grid; MACE-MP-0 has no native repulsion and is not cascade-qualified; no LAMMPS, in-repo ASE integrator, stopping off) were run through `scripts/cascade/run_cascade_study.py` and `deployments/frontier/jobs/job-cascade-study-frontier.sh`, summarised by `scripts/cascade/summarize_cascade_study.py` against the sourced Fe Ed=40 eV and arc-dpa parameters (Nordlund 2018, `benchmarks/known_answers/cascade_literature.json`). Threshold scan (jobs 5999730 and 6000141; Fe bcc 6x6x6, 432 atoms, 50 K, directions 100/110/111, 10-150 eV, 3 realizations per point, both potentials; 288 runs, all numerically stable, 221 flagged by the boundary check): the displacement probability is noisy and non-monotonic (for example 0.33 at 20 eV and 0.00 at 25 eV with ZBL), no direction-resolved or pooled threshold is stated, and the pooled P reaches only 0.67 (ZBL) and 1.0 (base, 150 eV only) so the mean-threshold estimate is not meaningful; the statistics are too few. Size study (job 5999731; 1 keV imposed PKA, ZBL, 300 K, 4 realizations per size): mean Frenkel pairs 86 (1024 atoms), 3.5 (2000), 4.8 (3456); the 1024-atom cell is not usable, 2000 to 3456 atoms fails the 15 percent tolerance (relative change 0.26), and all 12 runs are boundary-flagged; the sourced arc-dpa estimate at damage energy equal to 1 keV is 4.8 pairs and NRT is 10, a consistency check only, not validation. Fe-Cr 10 percent alloy demonstration (job 5999732; 2000 atoms, 4 realizations, ZBL): 1-6 Frenkel pairs (mean 2.8) and 38-48 antisites per run, all boundary-flagged, one cell size so no convergence statement. Physical NEB (Al vacancy hop, 9 images): job 5999575 failed on the `nimage` setting, 5999694 was killed by the 3000 s driver timeout and 6000142 by the 6000 s timeout at its 2 h limit in path iteration 9; the barrier estimate was still moving (0.80, 0.74, 0.73, 0.72, 0.69, 0.68 eV in iterations 3-8), so no barrier is reported and no literature comparison was made. OpenMC W run: placeholder flux and thermal chain, pipeline only, no sourced hard-spectrum chain. None of these results is qualified.

## Compute state

* Job 6002098 (`job-lammps-validation-frontier.sh`, module `lammps/20240829.1-mpi-omp`, 56 MPI
  ranks, one CPU node) `COMPLETED`. 432-atom W `W_zhou.eam.alloy` single point: LAMMPS
  -3755.993279 eV vs ASE EAM -3755.993279 eV (2.4e-10 eV/atom), max force difference 5.0e-6
  eV/A. NVE, 16000 atoms, 2000 steps, 600 K start, seed 11: total-energy drift 9.6e-6 eV/atom,
  wall 3.56 s. This checks the binary and adapter only; it is not a cascade result.
* Job 6002498 (same job, `LAMMPS_SOURCE=build`, LAMMPS `stable_22Jul2025_update6` built by
  `build-lammps-frontier.sh`, Cray MPICH 8.1.32 at run time) `COMPLETED` with the same single point
  and drift values; NVE wall 3.53 s. Job 6002722 repeated it after a fresh rebuild in
  `external/lammps` with the same values (NVE wall 3.92 s). Not a cascade result.
* Job 5986052 (128-atom k-point test, meshes 4/6/8, 4 nodes) reported Slurm `COMPLETED`, but all
  three `pw.x` runs ended with exit 139 (segmentation fault) after printing the FFT grid and
  before the first SCF iteration. No energies exist. Each run left a roughly 7 GB core file
  under `runs/qe-kconv-128atom/`. All shared libraries of `pw.x` resolve under the job's module
  stack (`ldd` shows none missing). A `gdb` backtrace of the `k4` core shows the fault in
  `buiol_write_record` (QE's in-memory buffer), called from `save_buffer` in `wfcinit`. The root
  cause is not established; no fix has been tried. The same binary and inputs need a one-node
  reproduction before any change to the sbatch scripts or the QE input.
* Reproduction on one node (128 atoms, 8 ranks, 36 k-points, `disk_io` default): job 5986978
  also exited 139 in `buiol_write_record` under `save_buffer` in `wfcinit`. The same input with
  `disk_io='medium'` (job 5987031) did not crash but made no progress: it printed the first
  SCF iteration header and was cancelled by the 20 minute limit (Slurm `TIMEOUT`), with no
  converged SCF. So `disk_io='medium'` avoids the crash in this test but is not shown to
  work; it is one variable changed, with an unproven outcome.
* Root cause and fix of the `pw.x` segfault (software-verified on one 128-atom debug job; no
  energies, nothing numerically validated). QE was rebuilt from scratch with the pinned
  toolchain `cpe/24.11`, `cce/18.0.1` (at the time, Frontier's default cpe/26.03 / cce 21.0.4
  was not used for QE; QE has since been rebuilt on cce 21.0.4 + rocm/7.2.0, see
  `docs/quantum-espresso-frontier.md`). A standalone reproducer showed that Cray `ftn` (cce 18, 19, 20) segfaults at run
  time on an array assignment inside an OpenMP `WORKSHARE` (orphaned; a rebuilt `pw.x` with
  `PARALLEL WORKSHARE` still crashed in the outlined region, found with a core dump taken in
  job 5988713). `PW/src/buffers.f90` uses that construct in `buiol_write_record` and
  `buiol_read_record`. Replacing both with an explicit-shape `PARALLEL DO` copy
  (`buiol_copy_z`; patch in `deployments/frontier/setup/patches/qe-cce-orphaned-workshare/`,
  applied by `build-qe-gpu-frontier.sh`) removes the crash: job 5988725 (same input, default
  `disk_io`) passed `wfcinit` and printed SCF iteration 1, then reached the 15 minute debug
  limit (`TIMEOUT`) with no converged SCF. No convergence or energy exists yet for the
  128-atom case; the wavefunction start-up alone takes several minutes.
* Slurm `COMPLETED` is not QE success. Launchers must propagate the `srun` exit code and
  check for `convergence has been achieved` and `JOB DONE`.
* See [multiproperty-selection.md](multiproperty-selection.md) for the property, selection,
  and acquisition workflow. All of it is software-verified only.
* The 1,024-atom input uses the provisional recommendation from the 54-site scans (100/1200 Ry,
  3x3x3 from the 0.10 k-spacing, MV 0.010, `conv_thr` 1e-7); the cutoff is not shown converged
  and no protocol is qualified. See
  [dft-parameterization.md](../examples/fusion_bcc_1024/dft-parameterization.md).
* Debug QoS is not sufficient for production 1,024-atom QE.
* With the `magnetism` block of `examples/fusion_bcc_1024/campaign.yaml`, every structure is prepared nonmagnetic, ferromagnetic and two-sublattice antiferromagnetic (`<structure>_<state>`); optional seeded collinear alternatives are a bounded start-state sample, not a ground-state search or finite-temperature model. Gas examples are nonmagnetic (`nspin: 1`). QE DFT+U settings are optional and carried into the SCF method identity and magnetic NEB handoff; no U values are scientifically recommended here.

## Tests

`tests/test_radiation_e2e_synthetic.py` chains alloy, transmutation, gas complex, mock
SPECTRA-PKA, PKA sampling and ranking, and checks composition, determinism and labels only.
Mock-executable tests are not nuclear-physics verification.
