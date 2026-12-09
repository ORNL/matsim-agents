# Generic EU-DEMO-class D-T sector: neutronics model, choices and sources

Status: **illustrative and unvalidated.** This is a parametric model built from open literature to give the
cascade stage a *real transported* first-wall neutron spectrum instead of a hand-written one. It is not an
EU-DEMO design model, and the numbers are not design-basis. `neutron-spectrum.json` carries
`qualification: unvalidated`.

## How each parameter is marked

- **V** = read in a source fetched during this work (Federici et al., Nucl. Fusion 59, 066013 (2019),
  doi:10.1088/1741-4326/ab1178, <https://iopscience.iop.org/article/10.1088/1741-4326/ab1178>). The table
  in the fetched text was garbled, so column assignment (DEMO-1 vs flexi-DEMO) is marked where uncertain.
- **A** = assumed, or recalled from general knowledge of HCPB blanket designs; **not checked against a
  source**. The HCPB design papers (MDPI Energies 16, 5377, doi:10.3390/en16145377; Appl. Sci. 16, 11775) returned
  HTTP 403, so the blanket internals could not be verified. Check these before any use beyond a demo.

## Geometry choices

| Item | Value | Mark | Basis |
|---|---|---|---|
| Machine class | single-null EU-DEMO HCPB-like tokamak, 16 TF coils | V | Federici 2019, Table 3 (16 TF coils); HCPB named as a blanket concept (Sec. 5.2) |
| Major radius R0 | 9.0 m | V | "R0 ~ 9.0 m for the more detailed models" (Sec. 3.1). Table 1 gives 8.4 m for DEMO-1 as garbled text; 9.0 was chosen |
| Aspect ratio | 3.1 → a = 2.903 m | V | Table 1 and Sec. 3.1 |
| Elongation, triangularity | 1.69, 0.33 | V (as κ95/δ95) | Table 1 gives the 95 % flux-surface values. They are used here as boundary shape values, which is an **assumption** (a real separatrix has larger κ, δ) |
| Plasma shape | Miller D-section, R = R0 + a cos(θ + asin(δ) sin θ), Z = κ a sin θ, 120-point polygon | A | standard parametrisation (Miller et al. 1998, recalled, unchecked) |
| Fusion power | 2.0 GW → 7.1e20 n/s total | V | 2000 MW (Table 1; "about 2 GW", Sec. 4.3.2); 14.07 MeV neutron per 17.6 MeV reaction |
| Sector | 22.5° (1/16), reflective side planes | A | symmetry of 16 TF coils; ignores ports, gaps, divertor, TF ripple |
| Blanket total thickness | 0.8685 m (inboard 0.755, outboard 0.982, averaged) | V (inboard 0.755 seen); 0.982 read in truncated text, recheck | Table 3, Sec. 3.1 |
| Layers, plasma outward | W 0.2 cm; EUROFER first wall 2.5 cm; HCPB breeder zone 75.15 cm; EUROFER back plate 9 cm; shield 30 cm; vacuum vessel 30 cm | W, EUROFER, AISI 316 VV materials: V (Table 2). Thicknesses other than the blanket total: **A** | breeder zone is the remainder that makes the blanket sum to 0.8685 m |
| Poloidal build | one uniform radial build, wrapped around the D-section (no inboard/outboard difference, no divertor) | A | simplification |
| Bounding | vacuum cylinder r = 15 m, z = ±8 m | A | |

## Materials (all **A**, recalled from typical HCPB literature)

- EUROFER97 (7.8 g/cc): Fe 89.06, Cr 9.0, W 1.1, Mn 0.4, V 0.2, Ta 0.12, C 0.11 wt %. Type: EUROFER is named
  as the structural steel (V); the composition is recalled.
- Breeder zone volume fractions: Be 0.38 (1.85 g/cc), Li4SiO4 0.12 (2.4 g/cc, 60 % Li-6), EUROFER 0.15, He 0.35.
- First wall: EUROFER 0.80, He 0.20. Back plate: EUROFER 0.60, He 0.40.
- Shield and vacuum vessel: AISI 316 0.60, water 0.40 (VV material AISI 316: V; fractions A).
- Be as an Be pebble bed and Li4SiO4 pebbles are homogenised; nuclear data ENDF/B-VIII.0.

## Source model

Plasma neutrons are sampled from a point cloud on the D-section with weight ∝ |J| R (1 − s²)², uniform in
the sector angle (profile exponent 2.0, **A**), energy from a Muir distribution at 14.08 MeV with kT = 15 keV
(**A**; typical core ion temperature, unverified).

## Normalisation and outputs

Flux per layer = tally × sector source rate / CAD cell volume (Pappus volumes). Energy grid: VITAMIN-J-175.
Outputs: `neutron-spectrum.json` (schema of the engine's `external openmc spectrum`), `transport-summary.json`
(TBR and checks).

## Reproduction

1. CAD env: `bash deployments/lux/setup/build-cad-dagmc-lux.sh` (conda; writes an explicit lockfile and build
   record; `CAD_DAGMC_LOCKFILE` restores an exact build).
2. Transport env: the DAGMC-enabled OpenMC build in `docs/external/openmc.md`.
3. Geometry (CAD env, `python -I`): `scripts/neutronics/build_demo_sector.py --out DIR`. Defaults: gmsh mesh,
   min/max facet 0.2/15 cm.
4. Transport (OpenMC env, `OPENMC_CROSS_SECTIONS` set): `scripts/neutronics/run_demo_sector.py --geometry DIR
   --out DIR/transport --particles N --batches B --seed S`.
5. Production: `deployments/lux/jobs/job-demo-sector-transport-lux.sh` (array of seeds), then
   `scripts/neutronics/merge_spectra.py`.

### Armour composition and damage

- `--armour-composition '{"W": 0.625, "Ta": 0.125, ...}'` (atom fractions, sum 1) and `--armour-density`
  (g/cm³, default 19.3) replace the pure-W armour. The default is unchanged.
- A `damage-energy` tally on the armour gives the damage energy rate (eV/s). The NRT dpa rate is
  0.8 × E_damage / (2 × Ed) / N_atoms, with Ed the atom-fraction-weighted displacement threshold (ASTM E521 /
  Konobeyev 2017: W, Ta, Re, Os 90; Hf 61; Mo 60; Cr, V 40 eV). Outputs: `armour_damage_energy_eV_per_s`,
  `armour_nrt_dpa_per_s` and `armour_nrt_dpa_per_fpy` in `transport-summary.json`. arc-dpa and cascade
  survival are not applied here.
- 2000 × 5 test: pure W 2.1 NRT dpa/FPY; W62.5Ta12.5Cr6.25V9.4Hf3.1Mo6.25 at 16.5 g/cm³ 3.4 NRT dpa/FPY
  (lower Ed of Cr and V); TBR 1.43 in both.

### DAGMC pitfalls found and fixed

- gmsh segfaults on BSpline surfaces: the shells use polygon wires.
- cad_to_dagmc 0.16 writes `FACETING_TOLERANCE` datasets; DAGMC 3.2.4 reads `FACETING_TOL` attributes, so it
  used an uninitialised tolerance (≈3e-317) and lost particles. `build_demo_sector.py` writes the attributes (1e-3 cm).
- The default mesher gives non-conforming facets between adjacent volumes (overlaps, lost particles). Explicit
  gmsh sizing removed all overlaps in `overlap_check`.

## Sanity checks (2000 particles × 5 batches test)

- TBR 1.43 ± 0.01 for a 100 % coverage slice: an **overestimate** (no ports, gaps, divertor); the requirement
  for the machine is ≥ 1.05 (V).
- First-wall flux ~5e14 n/cm²/s, in line with ~1 MW/m² wall loading (V: Table 3 ~1, Table 1 1.15 MW/m²).

## Limits

Generic and unvalidated; one uniform radial build; homogenised materials; no streaming paths, no divertor;
the plasma shape uses 95 % values. Next step to harden: obtain the HCPB design papers through a browser or a
library and replace every **A** above with a cited value.
