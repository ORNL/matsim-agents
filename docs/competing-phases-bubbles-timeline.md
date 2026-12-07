# Competing phases, gas bubbles and the transmutation timeline

Three capabilities for alloy-stability and irradiation studies. None of them has been run
with a real MLIP on a GPU or against DFT in this repository; the tests use an EMT stand-in
and constructed inventories.

## Competing-phase hull

```
matsim-agents thermodynamics competing-phases-plan  config.yaml
matsim-agents thermodynamics competing-phases-run   config.yaml
```

For each target (a structure file, optionally with `substitutions` such as W to Re at a given
fraction) the workflow relaxes the target and a set of prototype competing phases with the
configured MLIP, builds a pymatgen `PhaseDiagram`, and reports the energy above the hull
and a verdict (`stable`, `metastable`, `unstable`) in the `materials_classification`
vocabulary. Output: `competing-phases-report.json` and a resumable `relaxations.jsonl`.

Prototypes: unary bcc/fcc/hcp; binary Laves C14, Laves C15, A15 and sigma, for each element
pair. The set is not exhaustive.

Limits (also in the report):

- static MLIP energies at 0 K; no vibrational or magnetic free energy, so the BCC
  vibrational-entropy argument is not credited
- ideal-solution configurational entropy on the target only
- prototype set only; a phase outside it can undercut the hull
- no DFT validation of any hull energy

## Gas-filled bubbles

`CatalogSpec.bubbles` (`BubbleSpec`) adds the `bubble` family to the defect catalog: the
`size` vacancies nearest the supercell centre hold He or H at `gas_per_vacancy` ratios.
Labels are `bubble_V{size}_{gas}{count}`. These are starting geometries; nothing is
relaxed by the catalog and no equilibrium bubble pressure is implied. NEB maps the family to
the `vacancy` defect type with the mechanism `vacancy_cluster_rearrangement`.

## Transmutation timeline

```
matsim-agents inventory transmutation-timeline inventory.json \
    --spectrum-kind hard --citation "<chain and spectrum reference>" \
    --output timeline.json \
    --depletion-output depletion.json --depletion-elements Re,Os --n-target-atoms 1024
```

Reads a stored OpenMC inventory (OpenMC is not run) and tabulates atoms of each product
element per initial atom, as appm and as atomic fraction, against irradiation time. A time
series needs an inventory with several irradiated steps (several irradiation durations).
`--depletion-output` writes a `DepletionInput` for `kinetics build-sources`, using the mean
rate over the whole irradiated span, one substitutional atom per solute.

The chain check of `inventory`/`transmutation_inventory` is reused. A thermal-fission chain
or a missing hard-spectrum declaration makes the table advisory and blocks the
depletion output. A net-negative rate (burn-out) and gas elements are refused for the
depletion output.

Limits: one-group cross sections at one temperature with constant flux; no nuclear-data
uncertainty; bulk counts only (no defect-site or segregation information).
