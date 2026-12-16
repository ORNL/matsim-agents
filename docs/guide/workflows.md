# Choosing a scientific workflow

Start with the selection matrix, then copy a starter command. The later
sections explain how the workflows build on each other and the rules they
enforce. Command options are listed in the [command-line guide](cli.md).

## Workflow selection matrix

| Goal | Recommended entry point | Required inputs | Typical outputs |
|---|---|---|---|
| Bounded MLIP phase search without Python or LLMs | `matsim-agents explore check/run/summary` | exploration YAML with an `mlip:` block | ranked relaxations with resumable checkpoints; see [small phase search](../workflows/simple-exploration.md) |
| Relax one structure with an MLIP, DFT, or MLIP then DFT | `matsim-agents run <config.yaml>` | relaxation YAML (`mode: mlip`, `dft`, or `mlip-dft`) | run directory with provenance and optimized structure |
| Answer a characterization question (relaxed structure, energy ranking, hull stability) | `matsim-agents run <contract.yaml>` | characterization contract | report stating whether the evidence suffices; see [characterization](../characterization.md) |
| Qualify an LLM deployment before scientific use | `matsim-agents run <config.yaml>` | LLM check YAML | readiness report; see [LLM readiness](../llm-readiness.md) |
| Debate one hypothesis among several LLMs | `matsim-agents run <config.yaml>` | debate YAML with participants and rounds | transcript, verdicts, and model provenance; see [scientific debate](../scientific-debate.md) |
| One-shot objective execution with planning and summary | `matsim-agents objective` | natural-language objective; `--mlip-config` for relaxations; optional MCP configuration | planner/executor/analyst result; optional MCP records and audit |
| Call approved external tools or read resources | `matsim-agents objective` with `--mcp-config` | MCP extra, server configuration and an objective; no MLIP for MCP-only tasks | external MCP call records and JSONL audit; see [MCP guide](../mcp.md) |
| Interactive hypothesis generation with optional atomistic exploration | `matsim-agents chat` | `--mlip-config` (omit with `--llm-only`), LLM provider/model | chat transcript under `output_dir/chat/<session>/` + discovery artifacts under `output_dir/discovery/` |
| Optional single structure relax during chat | `matsim-agents chat` + `/relax <path>` | same as chat + structure path | one relaxation summary + optimized structure under `output_dir/single_relax/` |
| Trigger active-learning handoff during chat | `matsim-agents chat` + `/al [composition]` | same as chat + `--al-config`; composition optional (defaults to last discussed) | AL handoff (dry-run or run) |
| Reset conversation/discovery state during chat | `matsim-agents chat` + `/clear` | none | cleared session history and seen-composition state |
| Standalone active-learning loop (MD -> UQ -> DFT -> retrain/frozen) | `matsim-agents al run <config.yaml>` | AL YAML config (`mlip`, `md`, `acquisition`, `dft`, `trainer`, `loop`) + optional `--mlip-config` replacing its `mlip` block | iteration state dirs, dataset, optional retrained model logdirs |
| Config-only validation (no execution) | `matsim-agents al validate-config <config.yaml>` | AL YAML config + env vars used in `${VAR}` placeholders | resolved/validated JSON config dump |

## Screened structures and figures of merit

Completed `explore` rounds retain every generated candidate, including candidates
not selected for relaxation, backend errors and nonconverged attempts, under:

```text
<run-root>/scientific-output/round-0001/
  structures.extxyz
  manifest.json
```

The extended XYZ contains generated geometries and, where available, final
geometries. Each frame has a `screening_candidate_id`, round, geometry role,
status and model identifier. Available scalar figures of merit are attached to
the final frame with `screening_` prefixes: cell energy (eV), energy per atom,
energy difference above the lowest eligible candidate (eV/atom), maximum force
(eV/Angstrom), convergence flags and optimization-step count. Scores are never
attached to an initial geometry as if they had been measured there.

The JSON manifest joins each candidate to its generated/final frame indices,
complete candidate metadata, selection decision, relaxation result, error,
available figures of merit, model-file hashes, units and structure-file SHA-256.
An absent score is JSON `null`, not zero. Ranking values are snapshots using the
eligible cumulative evidence available at the end of that round; later rounds
do not overwrite these snapshots. Existing archives are checksum-verified.

```python
import json
from pathlib import Path
from ase.io import read

bundle = Path("run/scientific-output/round-0001")
manifest = json.loads((bundle / "manifest.json").read_text())
frames = read(bundle / manifest["structures"], index=":")
for record in manifest["candidates"]:
  generated = frames[record["frames"]["generated"]]
  merits = record["figures_of_merit"]
  if "final" in record["frames"]:
    final = frames[record["frames"]["final"]]
```

These are MLIP exploration results, not independently validated DFT properties.
The force-based `dynamically_stable_proxy` is not a phonon-stability result.
Relative energy above the observed minimum is not energy above a convex hull.
Properties not computed by this screening workflow (for example elastic or
transport properties) remain absent rather than being inferred. Keep the whole
run directory and model artifacts for provenance; the export is not an external
backup. This round export is specific to `explore`; active-learning MD/NEB
sampling has its separate documented archive contract.

## Minimum viable commands

Use these as starter templates; replace paths with your environment.
`hydragnn.yaml` stands for an `mlip:` block with your HydraGNN model:

```yaml
mlip:
  backend: hydragnn
  logdir: /path/to/hydragnn_logdir
```

```bash
# 1) Core graph: planner -> executor -> analyst
matsim-agents objective \
  "Relax examples/characterization/structures/MgO-rocksalt.vasp and summarize results." \
  --mlip-config hydragnn.yaml

# 1a) Core graph with the UMA relaxation backend
matsim-agents objective \
  "Relax examples/characterization/structures/MgO-rocksalt.vasp and summarize results." \
  --mlip-config examples/mlip/uma-s-1p1-omat.yaml

# 2) Interactive discovery chat
matsim-agents chat \
  --mlip-config hydragnn.yaml

# 2a) Interactive discovery chat with UMA relaxations
matsim-agents chat \
  --mlip-config examples/mlip/uma-s-1p1-omat.yaml

# 2b) Interactive chat with proposer/critic multi-LLM hypothesis debate
matsim-agents chat \
  --mlip-config hydragnn.yaml \
  --llm-peer-review \
  --critic-llm-provider ollama \
  --critic-llm-model qwen2.5:14b \
  --peer-review-rounds 2

# 2c) Multi-critic panel mode (multiple critics + cross-critique)
matsim-agents chat \
  --mlip-config hydragnn.yaml \
  --llm-peer-review \
  --critic-panel-models "qwen2.5:14b,llama3.1:8b,mistral:7b" \
  --critic-panel-providers "ollama,ollama,ollama" \
  --peer-review-rounds 2 \
  --critic-cross-critique

# 3) Agent graph discovery objective
matsim-agents objective "Find stable phases of Li2MnO3" \
  --mlip-config hydragnn.yaml

# 4) Standalone active learning run
matsim-agents al validate-config examples/active_learning/al_config.example.yaml
matsim-agents al run examples/active_learning/al_config.example.yaml

# 4a) Same AL config with a UMA surrogate
matsim-agents al run examples/active_learning/al_config.example.yaml \
  --mlip-config examples/mlip/uma-s-1p1-omat.yaml
```

## How the workflows fit together

### Composable scientific workflow hierarchy

The public workflows form a strict dependency ladder. Higher-level workflows
reuse lower-level services and their typed results instead of duplicating
relaxation, labeling, ranking, or provenance logic:

```text
scientific run directory + provenance + validation
    -> structure relaxation (MLIP | DFT | MLIP-to-DFT)
    -> uncertainty acquisition + DFT labeling (+ optional retraining)
    -> composition/phase exploration (+ optional embedded AL)
    -> property-driven agentic investigation and hypothesis revision
```

Every workflow writes a collision-resistant directory such as
`runs/2026-09-01T14-32-18Z_a8f31c/` containing the resolved request,
provenance, event stream, structures, calculations, datasets, models, and
results. Failed and unconverged calculations are retained with an explicit
reason; they are not silently dropped or included in phase rankings.

### Scientific workflow contracts

The authoritative guide to relaxation, active learning, phase exploration,
agentic investigation, approval gates, evidence levels, and current execution
status is [docs/scientific-workflows.md](../scientific-workflows.md).
Run-directory layout and restart rules are documented in
[docs/run-artifacts-and-restarts.md](../run-artifacts-and-restarts.md), while
scheduler-neutral ensemble DFT execution is documented in
[docs/distributed-dft-dispatch.md](../distributed-dft-dispatch.md).

#### Unified structure relaxation

Use `matsim-agents run CONFIG.yaml` with `mode: mlip`, `mode: dft`, or
`mode: mlip-dft`. The last mode performs an MLIP warm start and passes its
optimized geometry to VASP or Quantum ESPRESSO. See
`examples/relaxation/scientific_relaxation.example.yaml`. DFT execution
requires explicit approval by default.

#### Characterization contracts

`matsim-agents run CONTRACT.yaml` answers one question about given
structures, without an optimization objective: relaxed structure, energy
ranking of polymorphs, or thermodynamic stability against declared DFT
references. The contract fixes observables, units, minimum fidelity, methods,
tolerances, budget, and approvals; the report concludes only when the evidence
suffices (MLIP energies never establish stability) and otherwise lists what is
missing. See [docs/characterization.md](../characterization.md) and
`examples/characterization/`.

Campaigns and characterizations record every result, failure, hypothesis
revision, and review decision in a hash-chained, append-only evidence ledger
(`evidence-ledger.jsonl`), checked with `matsim-agents ledger verify`. See
[docs/evidence-ledger.md](../evidence-ledger.md).

#### Active-learning safety defaults

Active learning defaults to DFT label collection without retraining:

```yaml
trainer:
  enabled: false
  promote_model: false
  promotion_approved: false
```

`enabled: true` creates a candidate model. `promote_model: true` is a separate,
explicit decision that permits the next iteration to use it and additionally
requires `promotion_approved: true` after validation metrics have been reviewed. Newly labeled
frames are checked for finite energies/forces, correct force shapes, and exact
duplicate geometries; a SHA-256 dataset manifest records the DFT energy
reference and validation summary.

**Training needs elemental DFT references.** Every fine-tune trains against
pure-element DFT energies computed with the same DFT method as the labels:
HydraGNN trains on formation energies relative to them, and UMA and MACE use
them to put the labels on their foundation model's energy scale (DFT totals
from Quantum ESPRESSO, or VASP with other settings, differ from the foundation's
pretraining energies by large per-element constants). Set
`trainer.training_references` (a verified manifest or an approved elemental
phase plan) or `trainer.validation_reference_set`; `enabled: true` without one
is rejected when the configuration loads, before any MD or DFT runs. UMA and
MACE fine-tune with low-rank adapters by default (`trainer.finetune_mode: lora`;
`full` trains all weights), and `trainer.start_from: foundation` retrains the
configured model each time instead of the last promoted one. See
[Fine-tuning UMA and MACE](../mlip-training-and-promotion.md#fine-tuning-uma-and-mace).

**Evaluating fine-tuned MLIPs.** `python -m matsim_agents.workflows.active_learning.finetune_eval
--mlip-config FILE` fine-tunes the selected model (any backend) with the recipe in
the evaluation YAML's `fine_tune:` block. It splits a labelled dataset by a declared strategy (random frames, time blocks,
trajectories, structures, compositions, conditions, or AL iterations) into
train, validation, and test partitions with a content-addressed manifest and
leakage checks, selects between the foundation and fine-tuned model on
validation only, and evaluates the frozen choice on test and named test
domains with per-group errors. See [MLIP evaluation](../mlip-evaluation.md).

Held-out model energy comparisons and promotion use **formation-energy
errors**, subtracting each method's own elemental energies on the same fixed
reference geometries. These comparisons require a DFT-labelled elemental JSON
manifest in `trainer.validation_reference_set`. Force gates remain in place;
MD acquisition, polymorph ranking, and hull construction are not redefined.
See [Energy comparison and promotion](active-learning.md#energy-comparison-and-promotion).

#### Consistent multi-node DFT labeling

Where DFT runs is declared in the config's `resources:` block
([resource dispatch](../resource-dispatch.md)): the `dft` pool's nodes are
split into stable, disjoint groups of `nodes_per_job`, and each group processes
one serial queue, so a node is never reused while its preceding VASP/QE step is
still running. Ranks per node are the pool's devices per node times
`ranks_per_device`; threads per rank default to the cores per node divided by
the ranks. The plan is checked against the Slurm or PBS allocation before any
calculation starts, and the resolved layout is written to `placement.json`.
Set `dft.max_concurrent_jobs` to impose a lower concurrency cap; when omitted,
all complete `nodes_per_job` partitions are used.

#### Thermodynamic claims

`relative_phase_ranking` compares only converged candidates generated in one
exploration. `convex_hull_ranking` additionally requires a compatible,
method-identified elemental and competing-phase reference set and reports
formation energy, energy above hull, and decomposition. Residual forces are a
convergence filter, not a thermodynamic ranking term.

MLIP surrogate hulls perform a separate unary-reference search for every
model. Each target element starts from curated structures plus all compatible
AFLOW prototypes and, by campaign default, 50 pyXtal structures. Initial and
relaxed duplicates are identified with `StructureMatcher`; every relaxation
outcome remains in `unary_reference_search.json`, while only unique converged
polymorphs enter the phase diagram. The lowest corrected energy per atom for
each model defines that model's elemental endpoint. A missing converged unary
endpoint makes the hull provisional and suppresses formation/hull energies.
Isolated atoms are not hull endpoints; they are appropriate only for optional
cohesive or atomization-energy diagnostics (see
[energy conventions](../mlip-energy-conventions.md#reference-energies-pure-element-condensed-phases)).
Competing compound references are
currently model-scored at their manifest geometries, so these results remain
explicitly labeled `mlip_proxy` rather than DFT thermodynamics.

---
