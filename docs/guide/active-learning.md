# Active learning (MLIP and DFT)

## Active-learning loop (MLIP ↔ DFT)

The `matsim-agents al` subcommand runs an end-to-end active-learning loop
that grows a training set from DFT labels of structures the current MLIP
(HydraGNN, UMA, or MACE, selected by the config's `mlip:` block) is most
uncertain about. Both **VASP 6.6** and **Quantum
ESPRESSO `pw.x`** are supported as the labeller — the choice is a single
YAML field.

```
  MLIP ──────── MD ──► candidates ────────────────────────────────────┐
        ▲                       │                                            │
        │                       ▼                                            │
        │             ensemble / MC-dropout                                   │
        │             uncertainty + diversity                                 │
        │                       │                                            │
        │                       ▼                                            │
        │             top-K most informative                                  │
        │                       │                                            │
        │                       ▼                                            │
        │             DFT backend (parallel, in-allocation)                   │
        │             vasp_std  │  pw.x  (one toggle)                         │
        │                       │                                            │
        │                       ▼                                            │
        │             dataset.extxyz / dataset.db  (tagged with backend)      │
        │                       │                                            │
        │                       ├── default: retain validated labels          │
        │                       ▼                                            │
        └─ optional train + approved promotion ── next iteration ────────────┘
```

### Your campaign owns its config

The YAML files under `examples/` are **templates and illustrations**. They were
written for particular chemical systems, elemental references, cutoffs and
budgets. They are not a configuration for your campaign. Each campaign needs its
own `al.yaml` and its own elemental reference plan, covering every element that
can appear in its structures.

`matsim-agents al run` refuses a config that lives under `examples/`. To run a
template on purpose (for example a deployment smoke test), pass
`--allow-template` or set `MATSIM_ALLOW_TEMPLATE_CONFIG=1`. The checked-in
deployment jobs set this variable.

Before the first iteration, `al run` and `al validate-config` also check that the
training references cover every element in the seed structures. A missing
element stops the run.

### DFT attempt archive and resume

Each DFT single point or full DFT NEB attempt gets a unique directory under
`loop.out_dir/dft_attempts/<attempt_id>/`, outside the iteration directory.
`attempt.json` identifies the iteration, candidate or transition, backend and
outcome; a single-point attempt also retains its input structure and its QE or
VASP work directory. Dataset frames record the attempt ID and work-directory
path. Failed and interrupted attempts remain on disk. A retry
gets a new attempt ID and does not overwrite the previous files.

Candidate IDs must be unique within an iteration. On resume, incomplete
iteration directories are removed, but the attempt archive and the per-iteration
label cache remain. A converged cached label is reused only for the same
candidate, geometry and DFT method, when its archived input and output hashes still match;
otherwise a new attempt is made. A `prepared` attempt has no recorded outcome
and may have been interrupted before or during dispatch. Retaining every
attempt can require significant disk space; archive management is not automatic.
Resume refuses an iteration containing DFT work outside this archive instead of deleting it.

### Quick start

```bash
# 1. Generate a campaign directory from your own seeds or compositions.
#    Nothing in it is approved yet.
# The W-Ta-Cr-V-Hf-Mo campaign fine-tunes HydraGNN with the moment-size head
# (examples/mlip/hydragnn-walloy-moment-head.yaml; see
# docs/hydragnn-finetune-dataset-protocol.md, "Moment-size head"). Each magnetic label keeps
# its sites' starting directions (qe_start_mag), which the head takes as input, and for a
# moment-size head an FM/AFM start that converged to zero moments is not a duplicate of NM.
matsim-agents al init-campaign campaigns/wtacrvhfmo \
  --mlip-config examples/mlip/hydragnn-walloy-moment-head.yaml \
  --dft-backend qe \
  --composition W --composition Ta --composition Cr \
  --composition V --composition Hf --composition Mo \
  --preset frontier
#   -> campaigns/wtacrvhfmo/al.yaml
#      campaigns/wtacrvhfmo/elemental-phases.yaml   (proposed reference phases)
#      campaigns/wtacrvhfmo/references/*.extxyz     (starting structures)

# 2. Review elemental-phases.yaml: phases, magnetic states, k-points and the
#    review notes (for example: Cr, Fe, Co and Ni get nonmagnetic,
#    ferromagnetic and, for bcc, antiferromagnetic phases; the lowest energy
#    per atom is the reference; --magnetic-element replaces that list).
#    Elements that cannot be proposed safely are listed as
#    unresolved and must be added by hand. Then set phases_approved: true
#    in al.yaml.

# 3. Validate the resolved config (no run). --mlip-config swaps in any model.
export PW_BIN=... PSEUDO_DIR=...   # placeholders listed in al.yaml
matsim-agents al validate-config campaigns/wtacrvhfmo/al.yaml

# 4. Submit on Frontier
sbatch --export=ALL,AL_CONFIG=$PWD/campaigns/wtacrvhfmo/al.yaml \
    -N 64 -t 12:00:00 \
    deployments/frontier/launchers/run-active-learning-frontier.sh
```

`al init-campaign` never overwrites an existing campaign directory. Its
proposals are starting points, and the reference DFT still needs your approval
(`dft_approved`) before the elemental references are computed.
Generated nonmagnetic alternatives explicitly disable collinear spin polarization.
They reject conflicting spinor settings and, for VASP, fixed-magnetization settings;
review the shared DFT configuration before running those references.

### Backend toggle

The example YAML carries both backend sub-blocks; flip `dft.backend:` to
select one. The unused sub-block is ignored.

```yaml
dft:
  backend: ${DFT_BACKEND:-vasp}    # vasp | qe
  vasp:
    vasp_bin: ${VASP_BIN}
    potcar_dir: ${POTCAR_DIR}
    incar_template: ${PROJ_ROOT}/examples/active_learning/INCAR.template
  qe:
    pw_bin: ${PW_BIN}
    pseudo_dir: ${PSEUDO_DIR}
    pw_template: ${PROJ_ROOT}/examples/active_learning/pw.template
```

### Variable substitution in YAMLs

All AL example configs use shell-style placeholders that are expanded
at load time by `ALConfig.from_yaml`:

| Syntax                  | Meaning                                          |
| ----------------------- | ------------------------------------------------ |
| `${VAR}`                | required; raises if unset                        |
| `${VAR:-default}`       | falls back to `default` if unset                 |
| `${VAR:?error message}` | aborts with `error message`                      |

`al validate-config` and `al run` raise on an unset variable. `matsim-agents validate`,
`plan` and `run` list every unset variable, with its `:?` message, as a blocker (exit 3)
instead of stopping at the first one.

Resolution order: (1) `os.environ`, (2) optional top-level `vars:`
block in the YAML itself. Nested references inside `vars:` resolve
iteratively, so `VASP_BIN: ${PROJ_ROOT}/external/.../vasp_std` just
works. The `vars:` block is consumed before pydantic validation and
never appears in the parsed `ALConfig`.

### Seed sources for MD

`md.seed_source.kind` selects how initial MD structures are obtained:

- `paths` — a curated list of POSCAR / CIF / XYZ files on disk.
- `compositions` — an explicit list of formulas expanded into prototype
  seeds, with optional supplementary pyXtal seeds.
- `prompt` — the LLM proposes plausible compositions for a target
  objective (e.g. *“Pb-free halide perovskites for PV”*) and the loop
  materialises seed structures by running the same crystal-prototype
  enumerator used by the discovery wrapper. No curated structure
  collection is required.

For `compositions` and `prompt`, `max_phases_per_composition` caps
prototype-derived seeds and `n_random` requests additional pyXtal seeds
(default `0`); the generated count can be lower.

### Shared MD and NEB sampling

The legacy top-level `md:` block remains valid. For NEB-only or combined runs,
use `sampling.strategies`; each method writes candidates into the same
uncertainty selection, DFT single-point labeling, dataset, and optional
retraining pipeline. NEB endpoints must have compatible cells, periodic
boundaries, species, and stable integer `atom_id` arrays.
Endpoint constraints and per-atom magnetic moments must also match and remain
unchanged through relaxation. With a typed transition, the workflow rejects
relaxation that collapses the declared moving-atom displacement; without typed
mechanism metadata, that check is unavailable.

```yaml
sampling:
  strategies:
    - method: neb
      parameters:
        initial_path: /campaign/initial.extxyz
        final_path: /campaign/final.extxyz
        transition_id: vacancy-hop-001
        n_images: 7
        interpolation: idpp
        spring_constant_eV_per_A2: 0.1
        optimizer: FIRE
        climbing_image: true
        fmax_eV_per_A: 0.02
        max_steps: 1000
        uncertainty_interval_steps: 10
        max_pathway_uncertainty_eV: 0.25
```

Add a second strategy with `method: md` and its normal `MDConfig` under
`parameters:` to sample both methods in one AL iteration. A legacy `md:` block
can also be combined with a `sampling:` list containing NEB strategies. NEB
optimization uses ASE and the configured MLIP; it can optionally relax
endpoints through the shared MLIP structure-relaxation workflow. Forward and
reverse barrier uncertainty are computed from per-model energy differences on
the same fixed path, using the configured ensemble or MC-dropout method. The
dropout estimate shares each stochastic draw across all path images and never
drives the NEB forces. This does not measure uncertainty in the location of the
minimum-energy path. Missing uncertainty is recorded as unavailable, never as
low uncertainty. At most two images per transition are selected by default
(`acquisition.max_per_neb_pathway`).
When typed endpoint metadata marks structures as relaxed, the recorded MLIP
method must match the active model to reuse them; otherwise set
`relax_endpoints: true`.
NEB trajectory snapshots are recorded every ten optimizer steps by default;
`record_every` configures this interval while restart checkpoints are refreshed
each step.
Independent NEB strategies run concurrently when the `mlip` resource pool
provides multiple worker devices; results remain ordered by the configuration.
Without worker devices, the same strategies run serially with one cached model.

For an optional two-stage path, use a standard NEB first and add a climbing-image
refinement:

```yaml
        climbing_image: false
        fmax_eV_per_A: 0.05
        max_steps: 1000
        refinement_stage:
          climbing_image: true
          optimizer: FIRE
          fmax_eV_per_A: 0.02
          max_steps: 200
```

The refinement stage runs only after the initial stage converges and has its own
trajectory and restart checkpoint.

The shared AL loop labels selected NEB images with DFT single points and may
retrain/promote the common MLIP. This does **not** make those labels a
DFT-optimized NEB barrier. An optional top-level `escalation:` policy can
accept a converged MLIP barrier only when its configured uncertainty is
available and below the threshold, or escalate an excessive/missing estimate
to the existing QE NEB workflow. `mlip_only` never dispatches DFT and leaves
ineligible paths explicitly unaccepted. Full DFT escalation requires a typed
`transition:` for each NEB strategy, `dft.backend: qe`, a complete existing
`QENebConfig` under `escalation.dft_neb`, and a positive
`escalation.max_dft_neb_runs` budget. Generated endpoints are not dispatched
unless `allow_unrelaxed_endpoints` is explicitly enabled. Full DFT results
retain the qualification status produced by the QE workflow; escalation does
not imply scientific qualification.

For example, MLIP-only acceptance uses:

```yaml
escalation:
  policy: mlip_only
  max_pathway_uncertainty_eV: 0.25
```

`uncertainty_gated` uses the same threshold plus `dft_neb` and
`max_dft_neb_runs`; missing uncertainty triggers escalation rather than being
treated as zero. Each iteration records the decision, any QE NEB result, and
the consumed run budget in its `state.json`.

To pass an accepted barrier into the existing exploratory-kinetics contracts,
put a validated typed `transition:` and explicit assumptions under that NEB
strategy:

```yaml
kinetics:
  attempt_frequency_hz: 1.0e13
  temperature_K: 600
  prefactor_note: user-supplied attempt frequency
```

The generated `kinetics-evidence.json` preserves the MLIP/DFT result and
marks unqualified evidence as exploratory; it does not invent an attempt
frequency or promote MLIP evidence to DFT.

### Standalone sampling without active learning

Use the same `matsim-agents run CONFIG.yaml` interface with `random_seed`,
`mlip`, `sampling`, and `resources`, omitting active-learning and DFT fields:

```yaml
random_seed: 17
mlip:
  backend: mace
  family: mace_mp
  model: medium
sampling:
  strategies:
    - method: neb
      parameters:
        initial_path: /campaign/initial.extxyz
        final_path: /campaign/final.extxyz
        n_images: 7
resources:
  pools:
    mlip:
      nodes: 1
      devices: all
```

Replace the NEB strategy with an `md` strategy to run MD only, or list both to
run them together. `acquisition:` is optional and, when present, supplies the
same shared uncertainty method; standalone sampling does not select DFT labels,
update a dataset, or retrain. The standardized runner stores candidate frames
and method-specific results under its run directory.

Both the standard `matsim-agents run CONFIG.yaml` entry point and the
backward-compatible `al run` command execute active-learning configs.

### Random seed

The required top-level `random_seed` is the root of every random draw in the
run: pyXtal seed structures, MD velocities and thermostat noise, acquisition
(random scores and MC-dropout masks), the validation split, and each
iteration's fine-tuning. Each draw uses its own named stream of the seed; see
[Reproducibility and random seeds](../reproducibility.md).

### Energy-reference warning

VASP PAW totals and QE pseudopotential totals are **not** directly
comparable. Every frame written to the dataset is tagged with
`info["dft_backend"]`; never train one MLIP on a mixed
VASP+QE dataset without an explicit per-backend energy offset. See
[MLIP and DFT energy conventions](../mlip-energy-conventions.md).

### Energy comparison and promotion

For each method `m`, the comparison uses:

```text
formation_energy_m = (compound_total_m - sum_i(n_i * elemental_energy_per_atom_m[i])) / N
```

Each MLIP first evaluates the same fixed elemental geometries supplied with
the test. Its compound totals subtract **its own predictions**, while DFT
totals subtract **DFT elemental energies**. Do not subtract DFT references
from raw MLIP totals. O2 and other molecular references are divided by their
actual atom count. References are not independently relaxed by each model.

Use this for held-out evaluation of incumbent/candidate models and promotion:

```yaml
trainer:
  # Add these to an otherwise valid training configuration.
  compare_after_training: true
  validation_set: /path/to/held-out.extxyz
  validation_reference_set: /path/to/elemental_references.json
  promotion_max_energy_mae_eV_per_atom: 0.1
```

Promotion still requires its separate approval flags and force/regression
checks. `promotion_max_energy_mae_eV_per_atom` now limits
`formation_energy_mae_eV_per_atom`, not compound-fitted energy offsets.
Recalibrate historical thresholds on real held-out data; the value above is
an example, not a scientifically qualified recommendation.

For standalone energy evaluation:

```bash
python -m matsim_agents.workflows.active_learning.evaluate \
  --al-config /path/to/al-config.yaml \
  --test-set /path/to/held-out.extxyz \
  --elemental-reference-manifest /path/to/elemental_references.json \
  --out-json /path/to/metrics.json
```

Raw energy errors and elemental-baseline errors remain diagnostic outputs,
alongside force errors. Force-only evaluation needs no elemental manifest.
Training without model comparison, MD acquisition, within-method
fixed-composition ranking, and method-specific hull construction are unchanged.
Formation subtraction does not authorize pooling incompatible DFT methods
into a training dataset or hull.

The caller must supply converged pure-element DFT calculations; these
evaluators do not launch them. Campaign comparisons check coverage and the
DFT method signature before candidate training. Separate DFT protocols require
separate matching manifests, even when the comparison geometries are identical.
File-based energy comparisons and promotion require a matching compound
`*.extxyz.manifest.json` sidecar containing the data hash, DFT backend, and
method signature; missing metadata is an error. Fine-tune/evaluation propagates
verified method metadata into newly generated train/test split sidecars.
Campaign AL training accumulates within each formula's dataset across iterations
and restarts. Existing train/held-out assignments never change. Small batches
are retained, with training and promotion explicitly deferred until the
cumulative training and validation partitions meet their minimum sizes;
there is no automatic pooling across formulas or increase in DFT selection.
See [the manifest schema and compatibility checks](../mlip-training-and-promotion.md).

Full walkthrough — including templated INCAR / `pw.in` files, in-allocation
launcher details, and per-backend ROCm/MPI gotchas — lives in
[`examples/active_learning/README.md`](../../examples/active_learning/README.md).

---
