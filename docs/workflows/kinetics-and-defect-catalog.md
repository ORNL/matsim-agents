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
(`relax.chemical_potentials_eV`), otherwise they are `null`.

Config: `catalog{host, lattice_parameter_A, supercell, solutes, transmutation,
vacancy_clusters, voids, sia_dumbbells, sia_sites, sia_clusters, loops, vi_pairs,
solute_vacancy, solute_sia, solute_pairs, gas}` plus optional `relax{mlip, fmax_eV_per_A,
max_steps, chemical_potentials_eV}`. Every atom carries a stable integer `atom_id`.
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
`prefactor_note`, and optionally `vibrations` / `vibrations_file`. Uses `add_candidate_transition` and `attach_neb_result`; skipped records are
reported. `kinetics validate NETWORK --initial-state X` reports evidence coverage and reachability.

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
`max_events`, `require` (`exploratory` default). `require: qualified` is refused unless the network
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

## Not covered

Magnetic state of W/Fe alloys, DFT qualification, harmonic-TST prefactors (a user-supplied
attempt frequency is recorded as an assumption) and the cluster-dynamics driver.
