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
`DIR/<label>/neb-mlip-record.json` and `DIR/summary.json`. States are identified by declared
labels (`defect_config_id`), so relaxed hops chain into one network.

## 3. `kinetics build-network CONFIG.yaml --out network.json`

Config: `network_id`, `records` (files or directories), `attempt_frequency_hz`,
`prefactor_note`. Uses `add_candidate_transition` and `attach_neb_result`; skipped records are
reported. `kinetics validate NETWORK --initial-state X` reports evidence coverage and reachability.

## 4. `kinetics kmc CONFIG.yaml --out DIR`

Config: `network`, `initial_state` (a catalog `entry_id`), `temperatures_K`, `n_trajectories`, `seeds`, `horizon_s`,
`max_events`, `require` (`exploratory` default). `require: qualified` is refused unless the network
validation reports qualified evidence. Output: `ensemble-T<T>-seed<s>.json` per run and
`summary.json` with first-passage rates and an Arrhenius fit (a fit of first-passage rate, not a
single barrier). Censored runs bias first-passage statistics and are flagged.

## Not covered

Magnetic state of W/Fe alloys, DFT qualification, harmonic-TST prefactors (a user-supplied
attempt frequency is recorded as an assumption) and the cluster-dynamics driver.
