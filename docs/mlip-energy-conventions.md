# MLIP and DFT energy conventions

This page states, for each MLIP backend, which energy labels it was pretrained
on, which labels it is fine-tuned on, which reference energies are used, and
what it returns at inference. The procedures are described in
[MLIP training references and model promotion](mlip-training-and-promotion.md);
this page explains the conventions behind them.

## Units

Every energy, force and stress inside matsim-agents is in eV, eV/Å and eV/Å³,
whichever DFT code produced it. Quantum ESPRESSO output (Ry, Ry/Bohr,
Ry/Bohr³) is converted once, when it is parsed, with the CODATA 2014 constants
of `ase.units` (the same values `ase.io` uses):

| Quantity | Factor |
|---|---|
| Ry → eV | 13.605693012183622 |
| Bohr → Å | 0.5291772105638411 |
| Ry/Bohr → eV/Å | 25.711033545240323 |
| Ry/Bohr³ → eV/Å³ | 91.81576765360094 |

Values that are already in eV are never converted again. The maximum atomic
force is computed from the per-atom force vectors; QE's `Total force` line is
the norm of all forces together and is kept only under its own name
(`final_total_force_ry_au`). VASP output is already in eV and Å.

## Reference energies: pure-element condensed phases

Unit conversion does not make total energies from different codes comparable.
A DFT total is measured from a zero set by the pseudopotential or PAW dataset.
VASP PAW totals are measured relative to the reference atoms built into each
POTCAR, while QE totals contain the full pseudo-atom energy. For
example, the 2-atom Si cell in `tests/data/dft_outputs/qe/relax_converged`
has a QE total of −16.73962331 Ry = −227.754 eV, i.e. −113.88 eV/atom, while a
VASP-PBE bulk Si total is about −5.4 eV/atom. Both values are in eV; they
differ in their zero.

matsim-agents removes this zero with **pure-element condensed-phase
references computed with the same DFT method as the labels**:

```text
E_formation = E_DFT - sum over elements (N_element * e_element_reference)
```

`e_element_reference` is the lowest DFT energy per atom among the declared
phases of that element (bulk crystals, or a declared molecule such as triplet
O2), computed by `matsim_agents.workflows.active_learning.elemental_dft` and frozen in a
hash-bound manifest. QE and VASP references are never mixed.

Condensed phases are used because they are the endpoints of convex-hull
analysis: the elements sit at 0 eV/atom, a compound is stable against its
elements when its formation energy is negative, and formation energies from
QE and VASP become comparable. Isolated atoms would give atomization energies
instead; they are used only for optional cohesive or atomization diagnostics.
A constant shift per element changes absolute formation energies but not the
energy above the hull or the decomposition products, as long as one reference
set is used throughout. Training labels, inference restoration, evaluation
and hull analysis must therefore use the same frozen manifest.

## Conventions by backend

| Backend | Pretrained energy label | Fine-tuning energy label | Model output after fine-tuning | Energy returned by the calculator |
|---|---|---|---|---|
| HydraGNN GFM, OMat24 branch (index 7) | `E_VASP − Σ c_Z`, with `c_Z` a per-element linear fit | total-cell formation energy against the DFT condensed references | total-cell formation energy | formation energy + Σ `e_DFT_ref`, added once (DFT-reference total) |
| UMA, `omat` task | VASP-PBE total energy (through the checkpoint's normalizer and element references) | `E_DFT − Σ (e_DFT_ref − e_UMA_ref)` | UMA-scale total energy | the same value; no offset is added back |
| MACE-MP | VASP-PBE total energy (foundation `E0s`) | `E_DFT − Σ (e_DFT_ref − e_MACE_ref)` | MACE-scale total energy | the same value; no offset is added back |

Forces are the same in every convention, because a constant per element does
not change with atomic positions. Forces are always trained on the raw DFT
forces in eV/Å.

### HydraGNN

The GFM branch order is fixed by the pretraining `multi_model_list`
(`datadir0` … `datadir15`): Alexandria, ANI1x, MPTrj, OC2020, OC2022, OC25,
ODAC23, **OMat24 (7)**, OMol25, OMol25-neutral, OMol25-non-neutral,
OPoly2026, Nabla2DFT, QCML, QM7X, transition1x.

The OMat24 dataset has no pure-element energies, so HydraGNN pretraining
subtracts a per-element linear fit instead. Each OMat24 frame's training
label is `E_VASP − Σ_i c_{Z_i}` for the whole cell, with the 118 coefficients
stored in the dataset's `energy_linear_regression_coeff` attribute (for
example Nb −9.3475, Ta −10.6846, O −7.2109 eV/atom). The energy is the
sum-pooled output of the branch, and forces are its negative position
gradient. This relation was checked on 200 frames of `OMat24-v2.bp`
(largest difference 3.6 × 10⁻⁶ eV).

The fitted `c_Z` approximate per-element reference energies, so the branch
already predicts a formation-like energy. Fine-tuning moves it from the fitted
references to the declared DFT condensed references; the two differ only by a
constant per element. This adaptation does not claim that the pretrained head
used the DFT references.

Consequences:

- An **unmarked foundation checkpoint** returns `E_VASP − Σ c_Z`, not a DFT
  total. Compare it with DFT only through formation energies, each method
  using its own elemental energies.
- A **fine-tuned checkpoint** has an `energy-convention.json` bound to the
  checkpoint hash and the reference manifest. The calculator adds the DFT
  elemental baseline exactly once and refuses a second restoration.
- The fine-tuners take the **raw DFT totals** and build the formation labels
  themselves. A dataset that has already been converted is rejected.
- `energy-convention.json` records the fine-tune protocol under `finetune`:
  the protocol name, `energy_readout`, `backbone_from` (always `["OMat24"]`),
  `head_init`, the pretrained heads that were kept, and the freezing mode.
  `head_init` is `pretrained` for a fresh `graph` run, `new` for a fresh
  `node_sum` run and `resumed` for a resume or warm start. `pretrained_heads`
  is `["OMat24"]` for `graph` and empty for `node_sum`. A kept pretrained head
  starts from the `E_VASP − Σ c_Z` scale and is adapted to the DFT formation
  scale; this record makes that visible to evaluation.

#### Node-sum readout

The pretrained branch-7 energy is not extensive: its energy per atom on a
perfect lattice changes with the supercell size, so energy differences
between cells with different numbers of atoms are unreliable.
`finetune_hydragnn_newhead --readout node_sum` keeps the branch-7 backbone,
drops the pretrained energy decoder, and installs a new per-atom MLP whose
outputs are summed over the atoms. The cell energy is then a sum of per-atom
terms. Forces are still the negative position gradient of that energy.

- **Label.** A `node_sum` model is trained on an element subset of the OMat24
  pretraining dataset, on that dataset's own label `E_VASP − Σ c_Z`
  (`--energy-labels pretraining`). `hydragnn_adios_subset` extracts the
  subset. It checks every frame against the linear fit (within
  `LABEL_TOLERANCE_EV`) and refuses non-finite energies, forces, positions,
  cells and charge/spin values. `subset-manifest.json` records the source
  dataset, the elements, the split hashes and the coefficients `c_Z`.
- **Restoration.** `energy-convention.json` declares
  `hydragnn:omat24_linear_fit_label` and copies the subset manifest into
  `training-reference/`. The calculator verifies the checkpoint hash, the
  manifest hash and that the baseline equals the manifest's `c_Z`. It then
  adds `Σ c_Z` once, so it returns the dataset's DFT total energies. Only the
  elements of the subset are covered.
- **Recorded settings.** `newhead.json` records `head_index: 7`,
  `energy_readout`, `max_neighbours`, `charge`, `spin`, `magnetic_features`
  (`null` for a model without moment inputs), and for `node_sum` also
  `node_head` (layers and `activation`) and `backbone_activation`.
  The activations are `pretrained` (the GFM's ReLU) or `silu`. They apply only
  to `node_sum`; a `graph` record that carries them is refused. A
  `newhead.json` that lacks any required field is refused with a request to
  retrain. Older files are not given defaults.
- **Checking a model.** `scripts/diagnostics/hydragnn_extensivity_gate.py`
  measures the spread of energy per atom and the largest force on perfect
  lattices of increasing size, fits an equation of state and reports test-split
  errors, with pretrained branch-7 as the baseline. For a magnetic model,
  `--magnetic nm|fm=M|afm=M` sets per-site moments on every cell with the
  convention of `mlip_physics_eval.py` (`afm`: bcc only, `+M`/`-M` on the two
  sublattices of the cubic cell, which every supercell repeats). Held-out frames
  are evaluated at the DFT `magmoms` they were labelled with
  (`core.magnetic_labels.evaluation_probe`): a frame's own `initial_magmoms`
  are the SCF starting guess and are dropped, and a frame without DFT moments
  is evaluated with none. Without `--magnetic` the cells carry
  no moments, which a magnetic model refuses for a magnetizable element.

#### Magnetic-moment inputs

The graph-level `spin` in `graph_attr` is one number per structure, and
OMat24 stores the same value for every frame. It cannot tell an
antiferromagnet from a non-magnet. `finetune_hydragnn_newhead
--magnetic-cutoff R` adds per-atom moments `m_i` as node inputs to the
branch-7 backbone (`backends/mlip/hydragnn_magnetic.py`). Collinear moments
are taken as vectors along `z`.

- **Invariance.** The moments enter only through `|m_i|` and the channels
  `c_i^k = Σ_j φ_k(r_ij) (m_i · m_j)` over the graph edges within `R`.
  `φ_k` is a sine Bessel basis times a cosine cutoff, so the channels and
  their position derivatives go to zero at `R`. These scalars do not change
  under a joint rotation of lattice and spins, a rotation of the spins alone,
  time reversal `m → −m`, atom permutation, or periodic translation. They do
  separate ferromagnetic from antiferromagnetic order. The vector moments are
  not fed into PaiNN's vector channel: that would tie spin directions to
  lattice directions, as spin-orbit coupling does, and break the spin-rotation
  and time-reversal symmetry.
- **Injection.** After the graph conditioning of each message-passing layer,
  the invariant node features gain `spin_mlp(f_i) ⊙ gate(h_i)`. `spin_mlp` has
  no biases and its last layer starts at zero. The model therefore starts out
  identical to the model without moments. A structure whose moments are all
  zero keeps that output after training too. The new parameters
  (`magnetic_conditioning`) are trained under both the `frozen` and the
  `unfrozen` strategy. The energy depends on the positions through `c_i^k`,
  so the forces include the moment term.
- **Data.** Every training frame must carry its DFT per-atom moments
  (`magmoms`, as an ASE calculator result or a per-atom array); a frame
  without them is refused. The OMat24 subsets carry no moments, so
  `--energy-labels pretraining` with magnetic features is refused.
- **Inference.** The moments are inputs, not predicted: the energy of each
  magnetic configuration (for example NM, FM, AFM) is evaluated separately.
  They are required only when the structure holds a magnetizable element. The
  calculator takes, in order: the per-site `initial_magmoms`
  (`atoms.set_initial_magnetic_moments(...)`); else the task's optional
  per-element map `mlip.magnetic_moments` (muB, magnetizable elements only,
  0 for the non-magnetic state); else zeros if the structure holds no
  magnetizable element. A structure holding one with neither is refused.
  A map for a model without magnetic inputs is refused. The inference radius
  may not be below `R`.
- **Recorded settings.** `magnetic_features` records `num_radial`, `cutoff`,
  `hidden_dim`, `moment_scale` (moments are divided by it) and
  `magnetizable_elements`. A resume keeps the recorded value and refuses a
  different one. Training refuses a frame whose DFT moment exceeds
  `induced_moment_tolerance` (default 0.5 muB) on an element that is not
  declared magnetizable, since inference would give that element zero. A
  moment-size head with induced moments (`moment_head.induced`,
  `mlip.magnetic.induced_moments`) predicts the moment of every site without a
  direction, any element, from its neighbours' directions. It trains on those DFT
  moments, so no frame is refused (`docs/hydragnn-finetune-dataset-protocol.md`,
  *Moment-size head*, step 5).
- **Downstream tasks.** Relaxation, MD, NEB, characterization, radiation,
  materials properties, exploration and the LAMMPS ML-IAP bridge all go
  through this rule, so a non-magnetic material needs no moments. The LAMMPS
  bridge takes per-site moments by atom id (`initial_magmoms`); NEB endpoints
  must carry the same moments, since the images keep one magnetic state.
- **Structure edits.** ASE gives atoms added to a host with per-site moments
  a moment of 0, which a magnetic model reads as a non-magnetic site. The
  interstitial, dumbbell, crowdion, gas-complex and prismatic-loop builders
  therefore refuse such a host unless the inserted moment is given
  (`inserted_moment`, `GasPlacement.moment`; 0 for a non-magnetic atom), and
  refuse a moment for a host without per-site moments
  (`core/site_moments.py`). Workflow builders strip ASE's default moments for
  Fe, Co and Ni (`without_default_moments`), so a material's moments come
  from `mlip.magnetic_moments` or from the structure the user supplied. A
  refusal raises `MagneticMomentsError`; materials properties and the
  reference relaxations stop on it instead of recording a failed call.
- **Fixed-moment limitation.** The moments are inputs and are not relaxed or
  predicted. A relaxation, MD run or NEB keeps the magnetic state it was
  given, and the references, hull and defect energies reported
  (`MAGNETISM_LIMITATION`) refer to that state. They are not minimized over
  magnetic orderings.
- **Physics limits.** There is no spin relaxation and no search over
  orderings. The antiferromagnetic start is generated automatically only for
  the two-site bcc cell; bcc Cr is really an incommensurate spin-density wave,
  which no such cell represents. Reference, hull and defect results record the
  hash of the per-site moments they started from (`site_moments`,
  `surrogate_site_moments`), and a cached result written for another model
  identifier, which includes `magnetic_moments`, is refused.

#### Magnetic labels in the active-learning loop

- **DFT moments.** A QE label records the per-site moments that `pw.x` prints
  after the converged SCF (`DFTResult.magmoms_muB`, parsed by
  `core/qe_output.py`; zeros for an unpolarized run). Noncollinear runs, VASP
  labels and runs cut off before the block record `None`, which a magnetic
  head refuses. Only the `pw.x` layout `atom   N (R=...)  charge= ...  magn=
  ...` is read; the older `atom: N charge: ... magn:` layout is refused. The
  moments are written to the dataset as `magmoms`. A cached DFT label without
  `magmoms_muB` is not reused; it is recomputed.
- **Consistency.** Before the DFT specs are built, each candidate's per-site
  moments are checked against its magnetic configuration
  (`MagneticConfiguration.check_site_moments`): moments and QE starting
  magnetizations must agree, and a nonmagnetic state carries none. A mismatch
  raises `MagneticMomentsError`.
- **Converged state.** SCF can leave the requested state (for example, an
  antiferromagnetic start that collapses to nonmagnetic). Each label records
  `magnetic_state_requested`, `magnetic_state_converged` (from
  `classify_moments`) and `magnetic_state_relation` (from
  `compare_with_request`), and a warning is logged when the state is not kept.
  The label is still kept, since its training moments are the converged ones,
  but it is no longer evidence for the requested state. An elemental reference
  phase with per-site magnetizations records the same check as
  `magnetic_outcome` in the manifest audit, including when the collapsed phase
  becomes the selected reference.
- **States.** `ALConfig.magnetism` (`survey`, `states`, `nn_cutoff_A`; needs
  `dft.backend: qe`) labels every selected geometry once per requested state:
  `nonmagnetic`, `ferromagnetic` and `antiferromagnetic` (opposite moments on
  the two sublattices of the neighbour graph cut at `nn_cutoff_A`). A geometry
  with no antiferromagnetic order is labelled in its other states, and the
  candidate metadata records what is missing. `dlm_patterns: n` (default 0)
  adds n disordered-local-moment labels per geometry with at least two
  magnetic sites: distinct random up/down patterns at the survey moment sizes,
  half up and half down, seeded by `survey.seed` and the candidate id (ids
  `<candidate>-dlm-<fingerprint>`, metadata `magnetic_dlm`). n is the user's
  choice from the DFT budget: each such geometry costs n more labels. The
  geometries and compositions are those the loop selects; DLM adds no cells. The expansion runs after
  any `candidate_expander` and counts against `loop.max_dft_calculations`:
  geometries are kept whole, in selection order, while their states fit the
  remaining budget, and the loop ends when no selected geometry fits.
  Labels of one geometry in different states are distinct dataset frames;
  deduplication canonicalizes each site's moment with its element and position
  (`data.governance.label_identity`), so different spin arrangements on one
  geometry stay distinct. The states share the geometry's `trajectory_id`
  (from `magnetic_parent_candidate_id`), so a train/validation split keeps
  them in one partition. Dataset assembly also partitions by geometry
  (`structure_identity`): new states of a geometry already in the training or
  validation set join that set, and states of a geometry in an external
  `validation_set` are not appended.
- **Evaluation.** Model evaluation (`evaluate_frames`, and the elemental
  references it uses) runs each labelled frame at its DFT `magmoms`
  (`core.magnetic_labels.evaluation_probe`), replacing any other
  `initial_magmoms`. Elemental reference structures written by the QE
  elemental workflow carry their DFT site moments as a `magmoms` column; a
  cached elemental calculation without recorded moments is refused.
- **Fine-tuning.** `mlip.magnetic` (`cutoff`, `magnetizable_elements`,
  `num_radial`, `hidden_dim`, `moment_scale`, `induced_moment_tolerance`)
  passes `--magnetic-*` to `finetune_hydragnn_newhead`; see
  `examples/mlip/hydragnn-magnetic.yaml`.
- **Exploration.** A structure holding a magnetizable element needs
  `initial_magmoms` or `mlip.magnetic_moments` (an extxyz seed keeps its
  moments through MD).

### UMA and MACE

UMA's `omat` task and MACE-MP were pretrained on VASP-PBE totals. Their
fine-tuners keep that scale: each label is shifted by
`Σ (e_DFT_ref − e_model_ref)`, where `e_model_ref` is the base model's energy
per atom on the same elemental reference geometries. Formation energies
relative to the references are unchanged by this shift. The offsets are
written to `energy-alignment.json` with the dataset and manifest hashes, and
later fine-tunes reuse them so the scale does not drift. Its `finetune` field
records the backend, base model, protocol and adapter settings (for UMA also
the task heads and that their output is denormalized and element-referenced).

The UMA fine-tuner trains on fairchem's physical output: the raw head output
is denormalized and element-referenced with the checkpoint's own task objects,
as `MLIPPredictUnit` does at inference. The calculator is built with the same
`task_name`.

## Comparing models with DFT

For held-out evaluation and promotion, every method uses its **own** elemental
energies on the same fixed reference geometries:

```text
formation_energy_m = (E_total_m - sum_i(n_i * e_ref_m[i])) / N
```

DFT totals subtract DFT references; MLIP totals subtract that MLIP's
predictions on the reference geometries. Never subtract DFT references from
raw MLIP totals, and never train one model on mixed QE and VASP labels.

## Verification status

| Item | Status |
|---|---|
| QE unit conversion and per-atom maximum force | software verified against `ase.io` on real QE outputs |
| HydraGNN OMat24 branch label (`E_VASP − Σ c_Z`, index 7) | numerically verified on the pretraining data |
| HydraGNN formation fine-tuning and single restoration | software verified (CPU contract tests); GPU qualification pending |
| HydraGNN `node_sum` readout and pretraining-label restoration | software verified (CPU contract tests); Frontier training and extensivity gate in progress |
| HydraGNN magnetic-moment inputs (invariance, zero-moment identity, records) | software verified on a CPU model with the pinned forward loop; not yet trained on real magnetic DFT labels |
| QE per-site moments and magnetic AL states | software verified (parser tests on the `pw.x` 8.0 layout, AL dry-run); real spin-polarized W-rich labels in progress |
| UMA `omat` scale (normalizer and element references) | verified from fairchem 2.25 source; not checked numerically because no UMA checkpoint is available on Frontier |
| MACE foundation scale | software verified; not checked numerically here |
