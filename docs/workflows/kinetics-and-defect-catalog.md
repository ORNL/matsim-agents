# Defect catalog, MLIP NEB and kinetic Monte Carlo

Chain: `defects catalog` → `neb mlip` → `kinetics build-network` → `kinetics kmc`.
Every output is **exploratory**: MLIP barriers are never qualified, `magnetic_verdict` is
`not_assessed`, and `method_id` names the model. Example configs: `examples/kinetics_defects/`.

## 1. `defects catalog plan|generate CONFIG.yaml`

`plan` prints per-family counts and refused requests; `generate --out DIR` writes
`parent.extxyz`, `structures/<entry_id>.extxyz` and `manifest.json`
(`matsim-agents.defect-catalog/1`). `--relax` relaxes every entry with the HydraGNN MLIP (fixed
cell, branch-7 only) and adds `formation_energy_eV` and, for composition-balanced reactions,
`binding_energy_eV`. Formation energies need chemical potentials for non-host species
(`relax.chemical_potentials_eV`) or `relax.references: auto`, otherwise they are `null`.

**Reference chemical potentials.** The host potential is the relaxed parent energy per atom.
With `references: auto`, every other species in the catalog gets `mu = E/N` of an elemental
reference cell relaxed (positions and cell) by the same MLIP: the ASE default cell
(`ase.build.bulk`) or a file from `relax.reference_structures{El: path}`. Gases are explicit:
He and H are never taken from a bulk cell. Set `relax.gas_references{H: atom|molecule}`
(`atom`: one atom in a `gas_box_A` cubic box, default 15 A; `molecule`: H2 energy per atom;
for monatomic He both mean one atom). There is no default; an unlisted gas, or a reference
that fails or does not converge, is recorded as `unresolved` and its formation energies stay
`null`. Isolated-atom references in MLIPs are weakly trained, so treat gas formation energies
as indicative. `chemical_potentials_eV` always overrides an automatic value. The manifest
`relax.chemical_potential_provenance` records, per species, the source (`host_parent`,
`elemental_reference`, `reference_structure`, `gas_reference`, `manual_override`,
`unresolved`), the reference structure file, atom count, energy, relaxed path, whether the
cell was relaxed and the calculator `model_identifier`. Elemental references are single
phases at zero temperature (no magnetism or competing allotrope search) and need a
stress-capable calculator.

**SIA bundles I3/I4.** BCC has no mutually-first-neighbour triangle, so a 3- or 4-bundle at
`shells: [1]` cannot exist. With `sia_clusters.fallback_shell` (default 3, `null` disables) the
catalog enumerates, for the smallest shell above the requested one that admits a bundle, all
parallel <111> dumbbell sets containing the centre site whose every pair is within that shell
and not on one <111> row (2nn suffices for I3; I4 needs 3nn), deduplicated by pair-distance
signature and capped by `max_per_size` (default 6, most compact first). Each entry records
`parameters.rule` (`greedy_mutual_within_shell` for the original rule,
`mutual_within_fallback_shell` for this one), `fallback_shell`, `pair_shells` and the site
list; labels read `I4_111_mutual3nn_<pair shells>`. Existing entry ids are unchanged.
Vacancy clusters were never affected (grown by connectivity). The symmetry dedup uses the
pair-distance signature, which can in rare cases merge inequivalent sets.

Config: `catalog{host, lattice_parameter_A, supercell, solutes, transmutation,
vacancy_clusters, voids, sia_dumbbells, sia_sites, sia_clusters, loops, vi_pairs,
solute_vacancy, solute_sia, solute_pairs, gas}` plus optional `relax{mlip, fmax_eV_per_A,
max_steps, chemical_potentials_eV, references, reference_structures, gas_references,
gas_box_A}`. Every atom carries a stable integer `atom_id`.
Families outside the closed `DefectType` set (voids, loops, solute complexes, ...) keep their
real `family` in the manifest and map to the nearest `neb_defect_type`.

## 2. `neb mlip CONFIG.yaml [--dispatch --out DIR]`

Dry run by default (builds and validates every transition). Config: `mlip`, `catalog` (manifest
directory), `parent_id`, `neb{n_images, interpolation, climbing_image, optimizer, fmax_eV_per_A,
max_steps, relax_endpoints, ...}`, `transitions[]`. Each transition has a `label`, an optional
`mechanism` and exactly one of `structures{initial,final,moving_atom_ids,defect_type}`,
`hop{entry,mover_atom_id,into_site}`, `hops{entry,max_hops}` (all first-neighbour hops into
vacant sites) or `dumbbell{entry,atom_ids,new_axis,centre_shift}`. Endpoints are relaxed, then a
climbing-image NEB runs; one failure is recorded and the others continue. Output:
`DIR/<label>/neb-mlip-record.json` and `DIR/summary.json`; `DIR` must be new or empty. `${VAR}`
in `mlip` is expanded (environment, then `vars:`) and relative paths resolve against the config
file. Without a `mechanism`, a solute-vacancy hop is `solute_vacancy_exchange` for the solute and
`vacancy_hop` for a host atom. States are identified by declared labels (`defect_config_id`), so
relaxed hops chain into one network.

## 3. `kinetics build-network CONFIG.yaml --out network.json`

Config: `network_id`, `records` (files or directories), `attempt_frequency_hz`,
`prefactor_note`, and optionally `vibrations` / `vibrations_file`. Uses `add_candidate_transition` and `attach_neb_result`; a skipped record
adds nothing and is reported. Records that share a state keep the first one's geometry; each
event records its own endpoint fingerprints. `kinetics validate NETWORK --initial-state X` reports evidence coverage and reachability.

Prefactors. By default an event carries the fixed `attempt_frequency_hz` (an assumption). If
`vibrations` (inline) or `vibrations_file` (YAML/JSON list, or mapping with `transitions`) gives,
per `transition_id`, `frequencies_min_THz` (all modes of the initial minimum) and
`frequencies_saddle_THz` (saddle modes, imaginary mode removed: one fewer), the forward event gets
the harmonic-TST high-temperature (Vineyard) prefactor `prod(nu_min)/prod(nu_saddle)` from
`harmonic_tst.vineyard_prefactor_hz`. `frequencies_final_THz` (final minimum) enables the same for
the reverse event; otherwise the reverse keeps the fixed value. Every event records
`provenance.prefactor_source` (`harmonic_vineyard`, `fixed_attempt_frequency` or `none`), and
`build-network` prints the counts. Inconsistent mode counts or frequencies for unknown
transitions are errors, never silent fallbacks. Frequencies are inputs (for example from a
phonon run); no frozen-phonon MLIP route is wired in. Harmonic, high-T limit, no tunnelling or
anharmonicity; the barrier is still an MLIP NEB value and the result stays exploratory.

## 4. `kinetics kmc CONFIG.yaml --out DIR`

Config: `network`, `initial_state` (a catalog `entry_id`), `temperatures_K`, `n_trajectories`, `seeds`, `horizon_s`,
`max_events`, `require` (`exploratory` default), `fallback_attempt_frequency_hz` (exploratory
only; stands in for missing attempt frequencies). `require: qualified` is refused unless the network
validation reports qualified evidence. Output: `ensemble-T<T>-seed<s>.json` per run and
`summary.json` with first-passage rates and an Arrhenius fit (a fit of first-passage rate, not a
single barrier). Censored runs bias first-passage statistics and are flagged.

## 5. `kinetics cluster-dynamics CONFIG.yaml [--validate] --out DIR`

Drives `science/kinetics/cluster_dynamics.py`. Config: `temperature_K`, named `states`
(`n_vacancies`, `n_helium`, `n_hydrogen`, `environment`, optional `n_interstitials`/`solutes`),
`reactions` (by state name; table rate or barrier plus explicit attempt frequency, open-system
terms for gas exchange, `qualification` synthetic or exploratory), `sources`, `sinks`, an
optional `transition_network` import with an explicit `state_map`, `initial_populations`,
`times_s`, `steady_state` and an optional `uncertainty` block. `--validate` (alias `--dry-run`)
builds and checks the network (inventory conservation, mechanisms, rate basis) and prints a JSON
report without solving. Otherwise `DIR/cluster-dynamics.json` is written, labelled exploratory.
No rates, barriers or prefactors are defaulted; future-work features are rejected.

Mean-field (bimolecular) coupling is opt-in. Give `volume_m3` (the volume holding the cluster
counts), per-state `mobilities` (a table `diffusivity_m2_s` with its `table_temperature_K`, or
a `migration_barrier_eV` with an explicit `prefactor_m2_s`) and `bimolecular_reactions`
(`reactants: [a, b]`, `product` or `null`, and either a `capture_radius_m` for the
diffusion-limited coefficient `k = 4 pi r (D_a + D_b)` or a tabulated
`rate_coefficient_m3_s`). Rates are `k N_a N_b / V` (`k N_a^2 / 2V` for `a == b`); the system
is integrated with BDF and an exact Jacobian. Capture radii, diffusivities and prefactors have
no defaults; a diffusion-limited reaction whose reactants have no mobility is an error, and
`steady_state` is refused once bimolecular reactions are present (several steady states can
exist). Two optional diagnostics:

* `model_form: {observable_state, time_s, rel_tol}` solves with and without the bimolecular
  terms and reports `linear_adequate` or `bimolecular_coupling_matters` for that observable.
* `channel_sensitivity: {observable_state, time_s, candidate_states, candidate_reactions,
  candidate_bimolecular}` removes each configured reaction and sink in turn, adds each
  user-proposed candidate channel, and ranks the change of the observable.

The `uncertainty` block can also sample `attempt_frequency_log10_sigma`, `temperature_sigma_K`
and `capture_radius_log10_sigma`, and lists what remains unpropagated. A worked synthetic example
is `examples/kinetics_defects/cluster_dynamics_mean_field.yaml`.

## Not covered

Magnetic state of W/Fe alloys, DFT qualification, harmonic-TST prefactors (a user-supplied
attempt frequency is recorded as an assumption) and the cluster-dynamics driver.

## Building cluster source terms from a PKA spectrum (`kinetics build-sources`)

`matsim-agents kinetics build-sources SPECTRUM --yields Y.json --config C.json --out OUT.json [--depletion D.json]`
is a files-in/files-out wrapper over `pka_weighted_source` and `cluster_source_term`. It adds no physics and no
default for a scientific choice. `SPECTRUM` must be the reaction-labelled `PKASpectrum` (every entry has a
`product_kind`; the global SPECTRA-PKA blocks are refused).

- Displacement entries and transmutation daughters of host elements are counted as recoils of their element
  through the yield lookup (`on_uncovered`: `error`, `exclude`, `hold_nearest`).
- Host-element daughters are also reported as `host_composition_drift_per_target_atom_per_s`; they never become a
  `SourceTerm`. `host_daughters` must be set: `error` stops, `report_composition_drift` reports.
- Emitted light ions and non-host daughters need explicit `species_interstitial_sources` /
  `species_substitutional_sources` mappings (`ClusterSourceSpec`) and, for daughters, a `substitutional_fraction`.
  Their own recoil damage is not counted.
- `--depletion` adds solute production that is not a PKA recoil (for example Re and Os from (n,gamma) on W plus
  decay), as per-target-atom rates with provenance.
- The yield file holds `tables`, each with `defect_class`, `material`, `temperature_K`, `cascade_provenance` and `bins`
  (`element`, `low_mev`, `high_mev`, `estimate` = the full `EnsembleEstimate` fields, `spectrum_index`). It also
  records `spectrum_identity`, the SHA-256 of the spectrum the cascades sampled (`yield_spectrum_identity`).
  `build-sources` refuses tables without one, or with one that differs from the identity of `SPECTRUM`. An indexed
  bin is a position in the spectrum, so tables from another spectrum would be routed to the wrong entries.
- The identity hashes the spectrum with the rates of the entries not routed to the yield lookup (emitted light
  ions, non-host daughters) set to zero. The cascades may therefore sample either the full labelled spectrum or a
  copy with those rates zeroed. With the zeroed copy they never sample those entries, so they need no
  `emission_offset_A` and no species mappings (see below).

Write the yields file from the integrated cascade run (channel `reaction_products`, with `cascade_sources`) with:

`matsim-agents kinetics write-yields RUN/report.json --spectrum CASCADE_SPECTRUM.json --out Y.json [--observable vacancies ...]`

- `CASCADE_SPECTRUM.json` is the displacement-spectrum file the run sampled. Its SHA-256 must equal the report's
  `pka_source.sha256`.
- One table is written per observable build-sources can map: `vacancies` and `interstitials` (both, where the
  report has them, by default). `frenkel_pairs` is refused, because a pair count does not identify a cluster state.
- Only the bins of entries routed to the yield lookup (displacement recoils and host daughters) are written, with
  their spectrum indices unchanged. Bins of emitted light ions and non-host daughters, present when the cascades
  sampled the full labelled spectrum, are left out; `bins_not_routed_to_yields` records how many per table. An
  observable with no remaining bins is refused.
- `material`, `temperature_K` and `cascade_provenance` come from the report.

Zero-rate entries. A spectrum entry with zero total rate is never sampled. It therefore counts as absent in these
places:
- the emission check of a displacement spectrum (`emission_offset_A` and its justification are required only when
  an emitted light ion has rate);
- the nuclear workflow's emitted-product check;
- the species-mapping checks of `cascade_sources`.

The output is exploratory and not validated.
