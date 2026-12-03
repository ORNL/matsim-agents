# Scientific workflow contracts

`matsim-agents` is organized as composable scientific services. Higher-level
workflows call lower-level workflows and consume their typed results; they do
not reproduce relaxation, labeling, ranking, validation, or provenance logic.

```text
relaxation
  └─ active learning
       └─ composition and phase exploration
            └─ property-driven agentic investigation
```

## Capability and execution status

Per-backend tasks, evidence levels and requirements are in
[capabilities.md](capabilities.md); `matsim-agents capabilities check` reports
which backends can run in the current environment.

| Workflow | Public implementation | Current execution status |
| --- | --- | --- |
| Structure relaxation | `matsim-agents relax CONFIG.yaml` | End-to-end for configured MLIP, QE, and VASP environments; `dft.magnetic_configuration` maps a magnetic state to the VASP INCAR or the QE input |
| Active learning | `matsim-agents al run CONFIG.yaml` | End-to-end candidate generation, acquisition, DFT labeling, dataset growth, and optional retraining |
| Phase exploration | `matsim_agents.workflows.run_phase_exploration` | Programmatic workflow; relaxation and optional AL are composed through callbacks |
| Agentic investigation | `matsim_agents.workflows.run_investigation` | Programmatic orchestration and persisted hypothesis revision; numerical work is delegated to phase exploration |
| Cross-facility benchmark | `benchmarks/portability/run.py` | Separates deterministic workflow contracts from `--qualification compute`, which executes real MLIP and QE relaxation configs and emits a mandatory scientific summary |
| Characterization | `matsim-agents characterize CONTRACT.yaml` | Deterministic relaxation, energy-ranking, and hull-stability recipes against an explicit contract; tested with stand-in operators, not yet qualified on HPC ([Characterization contracts](characterization.md)) |
| Scientific debate | `matsim-agents debate debate.yaml` | Runs independently configured LLMs that challenge a shared hypothesis for a user-selected number of rounds, then persists the transcript and synthesis |

## Multi-model scientific hypothesis debate

The debate workflow is separate from phase exploration and numerical evidence.
It assigns the same hypothesis to at least two LLM participants. Within each
round, every participant sees the prior transcript and must identify which peer
claims it supports or disputes, expose assumptions, and propose falsification
tests. Speaking order rotates between rounds, so one model does not permanently
receive either the first-turn or last-turn advantage. In equal mode, every
participant produces an independent final verdict; no designated model is
allowed to reinterpret the panel or manufacture consensus.

Every round and final verdict also returns validated stable-ID scientific
hypotheses with separate claim, prediction, status, reason, and evidence IDs.
Peer critiques are not numerical evidence; MLIP- or DFT-supported statuses
require explicit evidence of the matching scope. Exact prompts are persisted
before calls and raw replies before validation. Invalid or incomplete states
fail closed rather than producing a successful debate result.

```yaml
hypothesis: "Pressure stabilizes a metastable silicon phase at room temperature."
rounds: 3
output_root: ./runs
debate_mode: equal
synthesis_method: independent_verdicts
participants:
  - name: theorist
    role: first-principles condensed-matter theorist
    provider: vllm
    model: Qwen/Qwen2.5-72B-Instruct
    base_url: http://localhost:8000/v1
  - name: experimentalist
    role: skeptical high-pressure experimentalist
    provider: ollama
    model: qwen2.5:14b
  - name: reviewer
    role: independent materials-science reviewer
    provider: openai
    model: gpt-4o-mini
```

Run `matsim-agents debate debate.yaml`. The run directory records resolved
participant identities, complete ordered transcript, synthesis, and provenance.
LLM statements remain hypothesis-level evidence until calculations or
experiments verify them. `max_transcript_chars` bounds the context sent to each
model (default 60,000) without truncating the transcript saved on disk.

`debate_mode: equal` is the default. Participant roles are ignored, all models
receive the same neutral system instructions, and
`synthesis_method: independent_verdicts` saves one conclusion per model. To run
an intentionally asymmetric panel instead, select `debate_mode: role_based`,
assign participant roles, and optionally use
`synthesis_method: designated_model` with `synthesis_participant`.

For all four supported combinations, complete configuration examples, output
semantics, and artifact definitions, see
[Scientific hypothesis debate](scientific-debate.md).

For deployment qualification across locally stored first-class catalog models,
use `benchmarks/portability/all_model_scientific_debate.py`. Unlike a
user-selected debate, this benchmark selects only checkpoint directories under
the configured parallel-filesystem model root, excludes entries temporarily
disabled by catalog policy, and fails closed unless every selected model
completes at least two rounds and the saved dialogue assigns a unique
contribution ID to every model turn.

“Supported” means that the workflow contract exists. It does not imply that a
licensed VASP binary, POTCAR library, QE pseudopotentials, or a particular MLIP
checkpoint is installed at a site.

## Defect and finite-temperature evidence

Defect formation-energy inputs can reference producer reports rather than copying
correction fields by hand:

- `matsim-agents defects charged-evidence qe-charged-input.json` reads host QE
  band-edge output and aligned host/defect potential cubes. The manifest must
  explicitly supply dielectric constant, Fermi level, planar axis, bulk-like
  grid indices and cube-unit conversion. The generated report is isotropic
  Makov-Payne plus planar mean alignment, not an anisotropic Freysoldt solver.
- `matsim-agents defects finite-size-evidence neutral-samples.json` fits
  `E_inf + A/L` from at least two explicitly converged, same-method, same-series
  neutral-defect samples. The defect-energy bundle rejects a sample that does
  not match the evaluated cell and formation energy.
- `matsim-agents defects formation-energy bundle.json` can consume those reports
  and a `thermal_evidence` report. The thermal producer uses
  `produce_defect_thermal_evidence` with one method-matched DFT force callback,
  relaxed host/defect structures and unary reservoir structures. It refuses
  incomplete or unstable spectra and reports Gamma-point harmonic evidence.
  `dft_backend_forces_fn` adapts the QE backend and an allocated
  `ProcessLaunch`; call `plan_defect_thermal_calculations` before dispatch to
  estimate force calls. The callback does not relax structures implicitly.
- `matsim-agents thermodynamics finite-temperature entries.json` ranks phases
  and, when `target_formula` is provided, computes a target hull. MC-derived
  entries must be evaluated at their sampled temperatures and use measured
  compositions; ideal-solution entropy remains an approximation. The alloy
  workflow currently fits a two-shell pair model; excess entropy still needs
  thermodynamic integration or a more expressive, validated Hamiltonian.
- `matsim-agents numerical-convergence run CONFIG.yaml --stage plan|submit|retry|collect|analyse`
  exposes the restartable QE convergence workflow. Scheduler stages require a
  job manifest. Campaigns still consume qualified reports explicitly; they do
  not silently launch extra DFT jobs.

Spin-spiral and DLM requests (`science.magnetism.advanced`) run only through a backend that
implements `execute_spin_spiral()` or `execute_dlm()`. Dispatch refuses any other object or
a non-JSON result and does not synthesize magnetic evidence. `VASPAdvancedMagnetismBackend`
(`backends/dft/vasp_advanced_magnetism.py`) implements both for VASP; there is no QE
implementation, and the QE magnetic writer rejects vector configurations rather than
translating them into collinear inputs.

- Spin spiral: one generalized-Bloch run of the magnetic unit cell with the spinor binary
  (`LSPIRAL`, `QSPIRAL` in reciprocal-lattice units, `LZEROZ`, `ISYM = -1`). The INCAR
  template must set `ENINI`, with `ENCUT` above it. Moments start in the plane normal to
  the rotation axis at the angle `2*pi*q.tau + phase_origin`, in the spiral's spin frame,
  whose z axis is the rotation axis. VASP prints site moments in the frame rotating with
  the spiral; the evidence reports them as printed and turned back to the moment at each
  atom. Spin-orbit coupling is refused.
- DLM: an ensemble of collinear runs with seeded up/down patterns balanced per species. A
  run whose converged moments no longer carry the sampled signs (up to a global flip) is
  refused, because `MAGMOM` only starts the spins. The reported free energy is the ensemble mean energy minus `T` times the ideal mixing entropy
  `k_B ln 2` per moment. It is an Ising-like estimate from a finite sample, not a
  coherent-potential DLM calculation.

Each request runs in its own directory under the backend's work root, named by a digest of
the request, so a second structure, q-vector or seed never overwrites earlier evidence.

VASP executes validated `MagneticConfiguration` objects; they require matching `atom_id` and
species identities. A collinear configuration sets `ISPIN` and per-atom `MAGMOM`. A
noncollinear or spin-orbit configuration sets `LNONCOLLINEAR`, `LSORBIT`, `SAXIS = 0 0 1`
(so moments are Cartesian) and three `MAGMOM` components per atom, runs with
`VASPConfig.vasp_ncl_bin`, and returns `DFTResult.magmom_vectors_muB` in input atom order;
spin-orbit runs default to `ISYM = -1`. `matsim-agents relax` applies the same mapping from
`dft.magnetic_configuration` (a structure file without `atom_id` is numbered in file order)
and reports `site_moments_muB`; a spinor relaxation needs `dft.launcher` to start the spinor
binary. For effective `ISPIN=1`, VASP reports a zero-valued moment array for every atom, matching
the Quantum ESPRESSO unpolarized convention; unresolved spin-polarized moments remain `None`.
INCAR overrides replace the template's assignment of the same tag, so a rendered INCAR never
states a tag twice. A spin-polarized magnetic configuration requests `LORBIT = 11` for per-site
moments unless the configuration sets `LORBIT` itself; a value below 10 is then refused.
The transport readiness layer audits EPW, Kubo-Greenwood, ShengBTE, and almaBTE
executables plus measured cost and remaining budget, but does not imply that an
external solver is installed or numerically qualified.

### Bounded Perlmutter numerical qualification

`deployments/perlmutter/jobs/job-qualify-real-models-perlmutter.sh` runs
`qualify_real_models.py` inside an allocated GPU node. It uses the repository's
isolated UMA, MACE, and HydraGNN environments and local model/DFT assets.
Set `PROJECT_ROOT`, `QUALIFICATION_ROOT`, and `QUALIFICATION_STAGE`.
`QUALIFICATION_SOURCE_ROOT` can point to a frozen source snapshot so queued jobs
do not execute subsequent checkout edits.

- `bootstrap`, with `QUALIFICATION_DFT_BACKEND=qe` or `vasp`, computes a real
  Si elemental reference, exercises a one-attempt UMA candidate relaxation
  budget, and collects two DFT labels. Training must defer with one permanent
  training frame and one permanent held-out frame.
- `resume` collects two more two-label batches using reproducible, distinct MD
  seeds. It requires all six labels to accumulate without moving old partition
  members, real UMA training to complete, and finite incumbent/candidate
  held-out metrics. It depends on its matching bootstrap.
- `mace` uses the accumulated QE-labelled data to exercise a two-checkpoint
  force-disagreement ensemble, one-epoch fine-tuning, candidate reload, and
  held-out comparison. It depends on the QE resume stage.
- `hydragnn` independently exercises the explicit BEST6 epoch-97 checkpoint's
  pinned OMat24 head in fp64 and bf16, requiring finite energies and forces.

Keep QE and VASP output roots separate: labels and elemental references are
method-specific and must not be pooled. Each backend performs at most seven
DFT single-points (one elemental reference plus six AL labels). Training is
one epoch per eligible iteration, and individual DFT calls time out after
30 minutes. Specify Slurm walltimes/account/queue at submission.
When a QoS submission-count limit prevents a separate resume job, the matching
bootstrap and resume can run sequentially inside one allocation, with resume
launched only after bootstrap succeeds.

Only successful stages write `<stage>-verified.json`; submission or scheduler
completion alone does not qualify the assertions. A documented promotion
rejection is valid gate evidence, not a failure of this software-path test.
This tiny Si protocol is not a convergence study, an accuracy certification,
a full multi-LLM campaign, or a multi-component phase-hull validation.

## Structure relaxation

`ScientificRelaxationConfig` supports three modes:

- `mlip`: relax entirely with the selected machine-learned potential;
- `dft`: relax directly with Quantum ESPRESSO or VASP;
- `mlip-dft`: perform an MLIP warm start, then refine the resulting geometry
  with DFT.

The configuration declares the structure, output root, geometry controls,
force tolerance, maximum steps, backend settings, and approval policy. Atomic
and cell relaxation are independent choices. Fixed atoms, charge, spin,
pressure, symmetry preservation, and parent-run lineage are explicit inputs.

See `examples/relaxation/scientific_relaxation.example.yaml` for the complete
shape. DFT modes require a `dft` block and, by default, explicit approval:

```yaml
mode: mlip-dft
structure_path: structures/Si.vasp
output_root: runs
geometry:
  relax_atoms: true
  relax_cell: false
approvals:
  before_dft: true
dft_approved: false
dft:
  backend: qe
  pseudo_dir: /path/to/pseudopotentials
```

## Active learning: three separate decisions

DFT labeling, retraining, and model promotion are intentionally independent:

1. Acquisition selects uncertain structures and DFT labels them.
2. `trainer.enabled: true` trains a candidate model from the augmented dataset.
3. `trainer.promote_model: true` allows that candidate to drive the next
   iteration, but only when `promotion_approved: true` is also recorded.

The safe default only accumulates validated DFT labels:

```yaml
trainer:
  enabled: false
  promote_model: false
  promotion_approved: false
```

This is not a frozen or incomplete form of active learning. It is a valid data
acquisition workflow whose output can be reviewed and trained offline. Enabling
training does not silently replace the deployed model.
With `trainer.enabled: false`, comparison/promotion flags are inactive and
elemental-reference or held-out comparison metadata is not required. Labels
and dataset provenance are still validated and recorded for offline training.

New DFT frames are checked for finite energy and forces, correct force shape,
and duplicate geometry. Dataset manifests preserve hashes, backend identity,
energy-reference metadata, and validation outcomes. VASP and QE energies must
not be mixed without an explicit, recorded reference transformation.
For fully non-periodic structures, duplicate/held-out overlap identities use
species-labelled interatomic-distance environments rounded to six decimal
places in angstroms. This tolerates coordinate serialization noise and detects
reordered, translated, or rotated molecular copies independently of an
unused vacuum cell. Reflections also share this distance identity; it is a
conservative overlap guard, not a unique identifier for molecular chirality.
Periodic structures retain their existing cell-metric/translated-site identity.

The full-suite CI job installs CPU-only PyTorch pinned to the HydraGNN
dependency contract. Pinned-head precision/autocast and uncertainty/dropout
regressions are mandatory CPU tests, not skipped when PyTorch is missing.
For local full-suite validation, install PyTorch before running
`bash scripts/check.sh test` or `bash scripts/check.sh coverage`.
Real VASP/QE warm-start tests still require their facility executables, model
artifacts, and configured environment variables; CPU PyTorch alone does not
enable those scientific runs.

## Combined MLIP training and independent DFT ranking

A formula campaign can run both DFT tasks in a deliberate order:

1. Explore/rank structures with the incumbent MLIP.
2. Acquire single-point DFT labels through active learning and optionally train
   a candidate MLIP from that labelled dataset.
3. If a candidate is promoted, rerun MLIP exploration with the promoted model
   before selecting structures for final DFT refinement.
4. DFT-relax those structures and compatible competing-phase references, then
   recompute the convex-hull ranking.

The final refinement stage is an independent ranking check: it records its
candidate and reference inputs, relaxed structures, energies, method signature,
reference-set ID, and the model identifier that selected the candidates. It
does not append its calculations to the active-learning training dataset. The
workflow hashes that dataset before and after refinement and fails if it
changes. Each formula writes an ordered `campaign_stages.json` record so
completed, skipped, blocked, and interrupted stages are visible. When model
promotion and final DFT refinement are both configured, post-promotion MLIP
reevaluation is required.

The Perlmutter campaign supports either an external held-out file
(`MATSIM_CAMPAIGN_PROMOTION_VALIDATION_SET`) or a fresh-label holdout
(`MATSIM_CAMPAIGN_PROMOTION_VALIDATION_FRACTION=0.2`), not both. The latter
reserves 20% of each AL label batch before training; promotion still requires
explicit approval and passing the configured energy, force, improvement, and
minimum-frame thresholds. Final DFT ranking calculations are never used for
this split.
By default, a requested post-promotion reevaluation stops the formula if no model
is promoted. `MATSIM_CAMPAIGN_CONTINUE_ON_PROMOTION_REJECTION=1` explicitly allows
final DFT ranking from the unchanged incumbent exploration instead; the skipped
post-training stage and failed promotion metrics remain recorded.

Submit the bounded seven-LLM Nb-Ta-O run with:

```bash
bash deployments/perlmutter/jobs/submit-nb-ta-o-combined-bounded.sh
```

This requests 16 GPU nodes for six hours on `m5216_g`/premium, with at most
three formula attempts, three AL iterations, and 64 DFT calculations. Each
formula selects up to ten MD frames, trains UMA for five epochs with an 80/20
split, and independently DFT-refines up to two ranked structures plus the
included elemental/competing references. UMA, three MACE models, and HydraGNN
provide MLIP screening and proxy-hull cross-checks. QE uses explicitly pinned
80/640 Ry cutoffs, a 4x4x4 solid-state mesh, and a 0.01 eV/Angstrom relaxation
force tolerance; molecular O2 uses the separate triplet/Gamma reference setup.
The hull is bounded by its generated reference coverage, not an exhaustive
phase diagram. These settings are not yet convergence-tested: final DFT
ranking is higher-fidelity validation than the MLIP proxy, not a claim of
publication-grade converged thermodynamic stability. Walltime can interrupt
the run before all stages complete.

DFT labels collected before final ranking may train the candidate MLIP; the
DFT-refinement results remain separate. If those final results are later used
for another training round, that must be a new dataset/model version and needs
a new independent final-ranking check.

### Campaign names and identifiers

The Perlmutter seven-model launcher assigns several distinct names; the output
directory name is not the campaign ID or the reference-set ID.

| Name | How it is assigned | Bounded-run example |
| --- | --- | --- |
| Slurm job name | The launcher's `#SBATCH -J` default is `campaign-formula-e2e-all`; submission can override it with `--job-name`. The bounded submission script uses `nb-ta-o-combined-bounded`. | `nb-ta-o-combined-bounded` |
| Campaign ID | For fresh discovery, the launcher passes `--campaign-id "nb-ta-o-e2e-all-${SLURM_JOB_ID}"` to the discovery driver. This ID is persisted in the campaign state. | `nb-ta-o-e2e-all-59359342` |
| Output directory name | `nb-ta-o--<workflow>--<short-git-sha>--j<SlurmJobID>`, generated automatically. | `nb-ta-o--7llm-uma-al-qe-hull--c848c79--j59359342` (illustrative) |
| DFT reference-set ID | When creating a new reference-energy set, the campaign uses `campaign-<DFT-method-signature>`. The signature is supplied through `MATSIM_CAMPAIGN_DFT_METHOD_SIGNATURE`. | `campaign-qe-pbe-pslibrary-80-640-k4-o2-triplet-gamma-v1` |

Slurm assigns `SLURM_JOB_ID` when the job is submitted. Outputs are placed under
`${RUNS_ROOT}/portability/` when `RUNS_ROOT` is set; otherwise the root is
`runs/` in the parent directory of the checkout. The saved state is
`<output-directory>/campaign/campaign_state.json`. Slurm stdout and stderr use
`<Slurm-job-name>-<SlurmJobID>.out` and `.err`, respectively, in the submission
working directory.

The directory convention is mandatory for new launches: the naming helper
generates `MATSIM_CAMPAIGN_RUN_TAG`, replacing any inherited custom tag.
The bounded submission script captures the
Git revision at submission; direct launcher submissions capture it at job
startup unless submission revision metadata was explicitly exported.
The Slurm job name and persisted campaign ID remain separate identifiers.
When `MATSIM_CAMPAIGN_STATE_SOURCE` is supplied, the launcher copies the existing
state instead of running fresh discovery, preserving its campaign ID even
though the new output directory has a new Slurm job ID.

The default workflow label `7llm-uma-al-qe-hull` denotes seven-model debate,
UMA active learning, and QE hull refinement. VASP replaces `qe` with `vasp`;
disabled refinement omits `-hull`. MLIP-only runs use `7llm-uma-screen`,
debate-only runs use `7llm-debate`, and single-call runs use `1llm-debate`.
Other screening MLIPs and detailed budgets remain in configuration rather
than lengthening the directory name.

The revision component uses `git rev-parse --short=7` on the captured commit
(Git can lengthen it to disambiguate). `run_identity.txt` records the full
source revision and dirty status, plus the runtime revision and dirty status.
Dirty status includes untracked files. This records provenance but does not
freeze the checkout: queued jobs can execute later edits, so compare source
and runtime identities when auditing results.

Historical artifacts are not renamed. Previously submitted job `59359342`
used `nb-ta-o-combined-bounded-59359342`; the descriptive example above
illustrates the new convention, not a renamed historical run.

The bounded DFT signature spells out the intended setup: `qe` (Quantum
ESPRESSO), `pbe` (functional), `pslibrary` (pseudopotential family), `80-640`
(wavefunction/charge-density cutoffs in Ry), `k4` (4x4x4 solid-state mesh), and
`o2-triplet-gamma` (the molecular oxygen reference), followed by the setup
version `v1`. This is a manually assigned label, not an automatically generated
settings digest. Keep it consistent with the actual configuration.

The reference-set ID is also a label, not a content hash or an immutable
snapshot ID: compatible competing phases may accumulate under the same ID.
Existing reference sets retain their supplied identifiers. Hull snapshot
versions distinguish the evolving hull states; method signatures, structure
hashes, and provenance provide additional compatibility and audit evidence.
See [Competing-phase reference hulls](./reference-hulls.md).

## Formation-energy comparisons and campaign promotion

Fine-tuning and held-out model comparisons use formation energies relative to
elemental DFT references computed with the labels' own method. Training
references, HydraGNN formation-energy labels, the approved elemental DFT
prerequisite, UMA and MACE fine-tuning, and promotion rules are described in
[MLIP training references and model promotion](mlip-training-and-promotion.md).

## Campaign benchmark comparisons

Campaign benchmark comparisons must contain observations from a single
pre-registered protocol digest. Both paired differences and statistical
comparisons reject mixed digests, including incomplete or metric-missing
observations. Compare each protocol separately rather than pooling effects
across different candidate pools, budgets, models, or DFT methods.
Treatment and control must be distinct arms, and paired metric values and
their differences must be finite before statistical analysis.
Paired sign-flip tests enumerate all assignments for up to 16 pairs. Larger
comparisons sample assignments and report the finite-sample-corrected
Monte Carlo p-value `(exceedances + 1) / (samples + 1)`, rather than a
potentially zero raw exceedance fraction.

## Phase exploration

`PhaseExplorationPolicy` controls relaxation, label collection, training,
promotion, and post-promotion reevaluation:

```yaml
relax_structures: true
active_learning: false
retrain_mlip: false
promote_model: false
reevaluate_after_retraining: false
ranking_mode: relative_phase_ranking
```

Retraining requires active learning. Re-evaluation requires `promote_model: true`
(which requires retraining) at configuration time, and successful model promotion
at runtime unless `continue_on_promotion_rejection: true` explicitly retains
incumbent results without reevaluation. Compute budgets may cap candidates, MLIP
relaxations, DFT calculations, AL iterations, and node-hours.
Candidate-count limits stop between formula attempts. The campaign orchestrator
passes remaining DFT and candidate-MLIP relaxation allowances to formula runners.
`n_random` remains the requested random-seed count per composition, in addition
to prototype seeds; it is never silently lowered to fit a relaxation budget.
`max_mlip_relaxations` caps candidate relaxation attempts across formulas,
including failures and both initial and post-promotion exploration. Each
budgeted attempt is checkpointed before launch, so interrupted attempts remain
charged on restart. Custom budgeted formula runners must honor `mlip_allowance`
and call `on_mlip_relaxation_attempt` before each attempt.
Generated seeds beyond the allowance remain recorded in
`unrelaxed_candidate_paths`, with `relaxation_budget_exhausted: true`; rankings
cover only the attempted subset, not the full generated search space.
This budget does not count optimizer steps, MD sampling, perturbation robustness
trials, or model-specific unary reference qualification. Those separate stages
retain their own configuration controls. Node-hour limits remain between-formula
stopping thresholds rather than interruptible hard caps; use scheduler wall-time
limits for allocation control. Historical campaign `n_mlip_relaxations` counts
recorded successful selected-stage results, whereas new attempts count both
exploration stages and failures; old missing attempt counts cannot be recovered
from that field alone.
Completion progress-callback errors are logged and stored in exploration
`callback_failures`, separately from relaxation `failures`. They do not
invalidate a successful relaxation or add an extra attempted/failed candidate
to the audit counts; the exploration continues with later candidates.

The AL callback receives `(composition, output_dir, retrain, promote_model,
promotion_approved)`. It must honor the promotion request and approval before
any model-changing side effects; the campaign adapter rejects mismatched controls
before invoking AL. A post-call guard additionally rejects unauthorized promotion
reported by the callback.

`PhaseExplorationPolicy` currently supports only `relative_phase_ranking`, which
compares converged candidates within one composition exploration and is not a
convex-hull claim. Requests for `convex_hull_ranking` are rejected by this
policy; use the `thermodynamic_stability` characterization recipe to calculate
energy above hull with method-compatible elemental and competing-phase
references. Residual forces filter unconverged structures; they are not added
to formation energies.

Each invocation creates a uniquely named registered run directory beneath the
configured output root. `request.json`, `resolved_config.json`, and
`provenance.json` capture the request, policy, effective exploration options
(including wrapper defaults and policy-enforced limits), and evidence level.
`results.json` stores the outcome, scientific context, candidate and relaxation
results, omitted runtime-only options, and SHA256 hashes for generated and
relaxed structures. `hull-follow-up.json` records whether the evidence warrants
human review for a separate thermodynamic-stability campaign, the reasons, and
the remaining prerequisites. It never launches that campaign. Failures after
run registration are also stored as terminal `failed` results and events, with
any completed exploration stage and available structure hashes retained.

The same registered-run envelope is useful across modalities, but its evidence
fields should remain domain-specific: relaxation records numerical stages and
convergence; investigations retain hypotheses and child runs; debate and LLM
checks retain prompts, model identity, and outputs. Hull follow-up assessment
belongs only to workflows where it is scientifically meaningful.
Relaxed DFT references, including unary endpoints, must match the declared
reduced composition before their energies enter the hull.
Campaign hull snapshots include only convex-hull reports matching the active
reference-set identifier. Incompatible reports remain stored for provenance,
but do not enter snapshot energies, vertices, or decomposition products.

## Agentic investigation

The investigation layer stores the original user request, the LLM-generated
scientific hypothesis, explicit property tasks, each phase-exploration result,
and subsequent hypothesis revisions. A new interaction can consume a previous
result without overwriting it. Run identifiers combine a UTC timestamp and a
random suffix, preventing concurrent studies from sharing a directory.

Single-LLM proposals and multi-LLM debate stages preserve exact prompts and
raw replies before parsing. Follow-up prompts include prior stable hypothesis
IDs and explicitly scoped evidence; a revision must retain every prior ID.
LLM-only discussion does not turn model opinions into numerical or DFT
evidence.

LLM proposals have `hypothesis` evidence. They do not become DFT or
experimental claims merely because a lower-level workflow was dispatched.
Formula merging rejects undeclared elements outside the campaign's fixed
element set even for directly supplied proposals and when charge-balance
screening is disabled. Rejected proposals remain recorded as inactive
candidates with their rejection reasons and participant attribution.

## Approval, evidence, and failure semantics

`ApprovalPolicy` exposes gates before DFT, retraining, and model promotion.
`EvidenceLevel` distinguishes hypotheses, MLIP predictions/relaxations,
low-fidelity DFT, converged DFT, higher-accuracy DFT, and experiment.
Stability reports carry their evidence level; only DFT convex-hull reports
enter a campaign's hull, and only converged DFT can establish thermodynamic
stability in a [characterization](characterization.md).

Every failed or rejected result must include a reason. Unconverged jobs remain
in the run record and are excluded from rankings rather than silently dropped.
Campaigns and characterizations also append each result, failure, hypothesis
revision, and review decision to an [evidence ledger](evidence-ledger.md).

Related documentation:

- [Characterization contracts](characterization.md)
- [Evidence ledger](evidence-ledger.md)
- [Distributed DFT dispatch](distributed-dft-dispatch.md)
- [Run artifacts and restarts](run-artifacts-and-restarts.md)
- [Cross-facility portability benchmark](../benchmarks/portability/README.md)
