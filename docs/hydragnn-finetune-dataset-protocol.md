# HydraGNN fine-tuning dataset for W–Ta–Cr–V–Hf–Mo: protocol, layout and rounds

This document fixes how the DFT dataset is built that fine-tunes HydraGNN before the
W–Ta–Cr–V–Hf–Mo campaign. Every calculation in the dataset must be traceable to this document.
- If a setting here changes, the change is a new commit to this file.
- Calculations already run keep the commit they were run under.

Status (2026-12-07): a production active-learning strategy (size-tiered, seed ensemble) is
proposed in "Production active learning" below. Earlier status (2026-12-05): the layout, naming convention, DFT settings and round plan are fixed. Round 0
is implemented: the generator `scripts/datasets/finetune_round0.py`, magnetic labelling and
collection in `scripts/datasets/near_equilibrium_qe.py`, and the job script
`deployments/lux/jobs/job-finetune-round-lux.sh` (section 4). Rounds 1 and 2 are still
**planned**. GPU-hour figures are estimates; the pilot measures the real cost.
Section 6 gives the reason for every choice and marks the choices the user imposed.

## 1. Why the dataset is needed

The base model fails the qualification gate (Lux job 461898). HydraGNN branch-7 of the BEST6
checkpoint gives:
- lattice-constant errors: W +0.5 %, Ta +2.3 %, Mo +1.9 %, V −4.8 %, Cr −2 %, Hf +2 %;
- bulk modulus B = 43 GPa for W and 1073 GPa for Cr;
- imaginary phonons in all six BCC crystals.

It therefore cannot drive sampling. The three rounds below bootstrap it:
1. Round 0 is geometric and uses no MLIP.
2. Round 1 is driven by HydraGNN once the round-0 fine-tune passes an entry check.
3. Round 2 is campaign-like active learning ending in the final gate.

Only labels from this dataset train HydraGNN. Older labels are **not** used in any fine-tuning:
- `runs/near-eq-qe` (80/960 Ry);
- `runs/near-eq-qe-100` (3×3×3 with the dense-mesh k-point correction);
- `runs/alloy-gas-labels` (3×3×3 with the correction, and built with the wrong BCC Hf constant);
- `runs/validation-qe`.

The jobs that were producing the last two were cancelled on 2026-12-05.

## 2. DFT settings (every calculation)

| Setting | Value |
|---|---|
| Code | Quantum ESPRESSO `pw.x`, Lux builds `external/quantum-espresso/lux/release/develop_omp5-gpu-2a3c7844` and `develop_omp5-cpu-47ac73d3` |
| Functional | PBE |
| Pseudopotentials | PAW pslibrary 1.0.0: `W, Ta, Cr, Hf, Mo, Re, Os`: `<El>.pbe-spn-kjpaw_psl.1.0.0.UPF`; `V.pbe-spnl-kjpaw_psl.1.0.0.UPF`; `H, He`: `<El>.pbe-kjpaw_psl.1.0.0.UPF` |
| Hubbard U | none |
| ecutwfc / ecutrho | 100 / 1200 Ry |
| Occupations | smearing, Marzari–Vanderbilt, degauss 0.01 Ry |
| SCF | conv_thr 1e-9 Ry, mixing_beta 0.3, electron_maxstep 300 (200 in round-0 jobs at d993d883 and in the checks) |
| k-points | **4×4×4 Monkhorst–Pack on every cell**, with no correction of any kind. H₂ and He gas references: Γ point in a 10 Å box |
| Cell size | 54 sites (3×3×3 conventional BCC) unless stated; elements are also run as 54-site cells so all frames have the same k-point sampling; round 2-A (planned) uses 128-atom cells |
| Labels | total energy, forces, stress, per-site magnetic moments, each used as computed |
| Timeout | `timeout_sec` 86,400 s in the round jobs (`job-finetune-round-lux.sh`, 24 h jobs); the older `job-near-eq-qe-lux.sh` uses 21,600 s |
| Checkpoint/restart | on for every `pw.x` run: stop at `min(timeout, job end) − 900 s, 3,600 s`; a stop at the 3,600 s cap resumes at once in the same job, a stop at the job end in the next job (section 2, *Checkpoint and restart*) |

Values come from `deployments/lux/jobs/job-near-eq-qe-lux.sh` at commit 4d315ae7. The reason for
each value, and whether the user imposed it, is in section 6.

Why 4×4×4. On a 54-atom cell, 4×4×4 samples the Brillouin zone like 12×12×12 on the 2-atom
cell. Against 18×18×18 that is within about 1.5 meV/atom and 0.11 GPa (W measurement,
`docs/hydragnn-stress-and-phonons.md`). The user rejected the earlier 3×3×3 + dense-mesh
correction. The campaign's 1,024-atom production cells keep 3×3×3, which already samples more
finely than 4×4×4 on 54 atoms.

### Magnetic states
- Every cell that contains Cr is run three times: NM (`nspin 1`), FM, and AFM.
- Cells with a single Cr atom are run NM and FM only.
- FM and AFM are collinear `nspin 2` runs with per-site `starting_magnetization` on the Cr atoms;
  other species start at zero.
- AFM uses the two-sublattice colouring of the BCC neighbour graph (the B2 pattern).
- Set 0-H adds random-sign starts as a frustration check.
- The starting magnitude is 0.1 (QE `starting_magnetization`, a valence fraction), as in
  `scripts/datasets/qe_protocol_check.py`. FM starts every Cr atom at +0.1. AFM gives each Cr atom
  the sign of its sublattice: + on the cube corners, − on the body centres. The sign is taken on
  the ideal cell before any strain, rattle or displacement. A cell whose Cr atoms all sit on one
  sublattice gets no AFM run.
- The Cr-free FM screen (set 0-C) starts every atom at +0.1.
- Random-sign starts (`frs`) draw ±0.1 per Cr atom from the structure's seeded stream.
- The start is stored per atom in the frame (`qe_start_mag`, with `atom_id`). It enters the
  structure fingerprint only for spin-polarized frames, so NM fingerprints are unchanged.
  `label` turns it into a `custom_collinear` magnetic configuration. QE groups the atoms of one
  element with the same start into one atomic type (`backends/dft/qe_magnetic.py`).
- The pilot checks that AFM starts stay AFM.
- Each magnetic state is a separate calculation in its own directory (section 3).
- A spin-polarized SCF that does not settle is rerun once with a more stable density mixing
  (`backends/dft/qe_scf_fallback.py`, `dft.qe.scf_fallback`). Two cases trigger it:
  - **A ferromagnetic start collapses.** This covers every start whose nonzero values all have
    one sign: FM and the Cr-free FM screen, but not AFM, random-sign or DLM starts. It is
    watched while `pw.x` runs (`backends/dft/qe_fm_collapse.py`, `dft.qe.fm_collapse`). The
    start counts as collapsed once `|total magnetization|` is at most 0.1 µB per cell on each
    of 20 consecutive SCF iterations, from iteration 40 on. `pw.x` is then stopped through
    `pwscf.EXIT`, so it writes its density first.
  - **Any spin-polarized SCF reaches `electron_maxstep`.**

  The rerun uses `mixing_mode='local-TF'` and `mixing_beta` 0.1, and starts from the saved
  charge and magnetization density (`startingpot='file'`, `restart_mode='from_scratch'`). It
  converges to the same `conv_thr`; no other input key changes.
  - The checkpoint records the switch as a second phase. A later job continues the fallback and
    never resumes the first input's SCF history.
  - The result is a label like any other, and `result.json` records why the fallback ran and
    with which mixing in `scf_fallback`.
  - The settings fingerprint is unchanged: mixing changes the path to an SCF solution, not the
    accuracy of the solution.

  Why FM starts collapse: bcc Cr has no stable ferromagnetic state. It orders as an
  antiferromagnet or spin-density wave (Fawcett, Rev. Mod. Phys. 60, 209, 1988). An FM start in
  a Cr-rich cell therefore loses its moment. In an ideal cell it ends nonmagnetic. In a rattled
  or disordered cell it can wander among weak-moment states without converging.

  Why the collapsed state is kept as a label: the moment-size head takes the moment directions of
  the FM start as input. The collapsed run is the only sample that teaches it that an FM order
  does not survive in that local environment, which is the case `build --moment-head` keeps as a
  separate sample (round-0 checks, section 5).

  What round 0 showed:
  - 20 FM runs, later 26, stopped at `electron_maxstep` 300 after 8–10 h each.
  - Three AFM starts decayed slowly over the 300 iterations: absolute moments went 27 → 14,
    16 → 1.4 and 9 → 0.08 µB per cell, with the accuracy stalled near 5e-7 Ry.
  - The collapse threshold is per cell, so a dilute moment of about 1 µB (Cr in Ta53Cr1) is
    never read as a collapse.
  - On the round-0 output the rule flags all 20 non-converging FM runs, at iterations 67–107,
    and none of the runs that keep a moment.

### Formation-energy references
HydraGNN is fine-tuned on formation energies `E_QE − Σ n_Z ε_Z`
(`data/formation_training.py`, with the method-signature check). The references ε_Z are:
- Cr: BCC AFM;
- Hf: HCP;
- all others: BCC NM;
- BCC Hf is also computed.

All references are computed in set 0-A with exactly the settings above.
`scripts/datasets/finetune_training_set.py` does not assume this list: it takes, per element,
the lowest-energy structure and magnetic state among the 0-A `eq`/`eos-*` frames (the
Birch–Murnaghan minimum when at least 5 volumes are labelled, else the lowest frame). It writes
every candidate to `references/audit.json`, so a different ground state shows up there.

### Lattice constants used to build cells
- The cells use PBE constants from `scripts/datasets/validation_sets.py:A_PBE`, mixed by Vegard's law.
- BCC Hf is 3.5567 Å: the BCC cell with the PBE HCP atomic volume (fixed in 4d315ae7). The
  round-0 equation of state of BCC Hf replaces this estimate.
- With it, the Vegard constant of the campaign alloy W34 Ta7 Cr3 V5 Hf2 Mo3 is 3.178 Å.

### Checkpoint and restart
A 54-atom spin-polarized frame at 6×6×6 can take longer than one job. Every `pw.x` calculation therefore runs
as one or more *segments*. Each segment stops cleanly before the job ends, and the next job on the
same run directory continues it. This applies to every `pw.x` calculation type: single points
through `QEBackend.run_one`, and relax, vc-relax and MD through `qe_relax.run_pw`. The code is in
`src/matsim_agents/backends/dft/qe_checkpoint.py`, with tests in `tests/test_qe_checkpoint.py`.

How QE stops and restarts (QE source of the Lux builds, `Modules/check_stop.f90`,
`PW/src/electrons.f90`, `PW/src/c_bands.f90`):
- `pw.x` stops when its wall time passes `max_seconds` (`&CONTROL`), or when a file
  `<prefix>.EXIT` (`pwscf.EXIT`) appears in the run directory or in `tmp/`.
- It checks at every SCF iteration, at every k-point of the diagonalisation and at every ionic step.
- On a stop it writes the charge density, the SCF restart data and, for relaxations, the BFGS
  history to `tmp/`. It then prints `Maximum CPU time exceeded` (or
  `Program stopped by user request`) and exits with status 255.
- Rerunning with `restart_mode='restart'`, `startingpot='file'` and `startingwfc='file'`
  continues the SCF, or the relaxation from its last ionic step.
- The Lux builds do not trap SIGTERM. A calculation killed by Slurm at the wall-time limit
  therefore saves nothing, which is why the stop is set before the job end.
- Nothing is written during the SCF. `electrons_scf` writes the charge density and mixing history
  once, after its loop ends (QE 7.4, `PW/src/electrons.f90`); no input keyword writes restart data
  every N iterations and continues. The `disk_io` text in `INPUT_PW` ("save charge to disk at each
  SCF step") does not match that code. A crash mid-SCF therefore leaves nothing to restart from.
  Round 0 lost frames this way: `r0-bin-W14Cr40-sqs01-rat01-afm` (job 463622) crashed with
  rc 235 after 11,245 s and 106 SCF iterations, and its `tmp/` held no restart data.

What the engine does (`checkpoint: {enabled: true, margin_sec: 900, segment_sec: 3600,
max_segments: 48}` in the QE config of `deployments/lux/jobs/job-finetune-round-lux.sh`):
1. Before each launch it writes the input fresh and adds `max_seconds`. The value is the earlier
   of `timeout_sec` (86,400 s in the round jobs) and the job end (`SLURM_JOB_END_TIME`), minus the 900 s margin.
   The margin covers finishing the current k-point and writing the restart files.
   With `segment_sec` set (`QE_SEGMENT_SEC`, 3,600 s by default in the round job) `max_seconds` is
   at most that, so `pw.x` writes its restart state at least once per hour and a crash loses at
   most one segment. A segment that stopped at this cap is relaunched at once in the same job
   from its saved state; it does not wait for the next job. A stop on a `pwscf.EXIT` file or at
   the job end is not relaunched. Each relaunch costs one write and one read of the restart files
   plus the `pw.x` start-up; this cost has not been measured on Lux.
2. If an earlier segment stopped, or was killed after QE had written `tmp/pwscf.save/`, it also
   adds the three restart keys. Without saved state the calculation starts again from scratch.
3. It refuses to resume when the fresh input differs from the one the checkpoint was written
   for. Any change to the structure, k-mesh or QE settings counts. Such a run must move to
   `superseded/` or use a new directory.
4. It refuses an input that already sets `max_seconds`, `restart_mode`, `startingwfc` or
   `startingpot`. It also stops after `max_segments` segments (20 by default, 48 in the round
   job, because hour-long segments add up over a frame's life, including from-scratch reruns
   after a crash), and will not start a segment with less than 60 s left.
5. A stopped segment counts as not converged. `label` writes its `result.json` with
   `converged: false` and the note `stopped; rerun the same input to resume`. The next `label`
   job on the same round reruns that frame, which resumes it.

Settings that must stay the same between segments: the QE build is not checked and must not be
changed, while the GPU and CPU slot layout may change. The checkpoint policy is not part of the
settings fingerprint: turning it on does not change the fingerprint of an existing label.

Files added to each run directory (section 3):
- `qe_checkpoint.json`, schema `matsim-qe-checkpoint/1`, with:
  - the SHA-256 of the fresh input;
  - per segment: restart or fresh, `max_seconds`, whether `segment_sec` set it (`capped`), start
    and end times, return code, wall time, and status (`stopped`, `done`, `failed`);
  - the total wall time.
- `pw.out.seg01`, `pw.out.seg02`, …: the output of each earlier segment. `pw.out` is the last one.
- `pw.in` is the input of the last segment, with the added keys. The fresh input is recorded
  only by its hash.

What is not covered:
- `neb.x` does not act on `max_seconds` in its path loop. NEB calculations keep the explicit
  restart stages of `backends/dft/qe_neb_stages.py`, which continue a path after an iteration
  limit or a failed process from hash-checked `.path` files.
- `ph.x` is not used in this protocol: phonons come from finite displacements run as `pw.x` single
  points.

Before a round is labelled, `deployments/lux/jobs/job-finetune-smoke-lux.sh` checks this on
Lux, in its own directory outside the dataset (`finetune_round0.py smoke` and `smoke-check`):
- **Stage `first`** (1 node, 1 h): Cr₂ AFM, Cr₂ FM and W₂ NM cells must finish, with their
  moments in `result.json` and through `collect`. The round-0 54-atom W27Cr27 AFM cell must stop
  at `max_seconds` and leave `tmp/pwscf.save`.
- **Stage `resumed`** (chained `afterok`): the 54-atom cell's next segment must restart from the
  saved state.
- The round's label jobs depend `afterok` on the second stage.

## 3. Directory layout and naming

All calculations live under
`/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k444/`:
```
README.md                 summary and pointer to this document
PROTOCOL.md               copy of this document, with the commit it was copied from
round-0/ round-1/ round-2/
  README.md               what the round contains
  structures.extxyz       all input frames of the round (one frame_id each), written by the generator
  manifest.json           frame_id -> family, formula, ordering, variant, magnetic state, seed,
                          generator commit, parent frame/trajectory
  runs/<frame_id>/        ONE directory per DFT calculation
      structure.extxyz      input structure, written once, never edited
      pw.in  pw.out         QE input and output (of the last segment)
      pw.out.segNN          output of each earlier segment of a resumed calculation
      qe_checkpoint.json    input hash and the list of segments (section 2, checkpoint and restart)
      tmp/                  QE outdir (wavefunctions, charge density, restart data), private to this run
      result.json           energy, forces, stress, moments, structure and settings fingerprints
  jobs/                   sbatch scripts and Slurm logs, named by job id
  superseded/             runs replaced later, each with a note saying why
```

### Run names
Each run directory is named by its `frame_id`. It is unique across all three rounds and contains
the cell's stoichiometric formula:
```
r<round>-<family>-<formula>-<ordering><n>-<variant>-<mag>
```

| Field | Meaning | Values |
|---|---|---|
| `r<round>` | round | `r0`, `r1`, `r2` |
| `family` | kind of cell | `el` element, `bin` binary, `ter` ternary, `hea` quaternary and higher, `def` defect, `neb` path image, `pair` short-range pair, `gas`, `tm` transmutation, `md`, `al` |
| `formula` | atom count of each element, in the fixed order W, Ta, Cr, V, Hf, Mo, then H, He, Re, Os | `W27Cr27`, `Cr54`, `W34Ta7Cr3V5Hf2Mo3` |
| `ordering<n>` | lattice or chemical ordering, with an index | `bcc`, `hcp`, `sqs01`, `rnd03`, `hgn` (HydraGNN trajectory) |
| `variant` | geometry | `eq`, `eos-m020` (−2.0 % linear strain), `strain-xy-p010` (Voigt xy +1.0 %), `rat02` (rattle 2), `disp-v3-a05` (phonon displacement 5 at volume 3), `T1500-s0420` (MD at 1500 K, step 420), `relax` |
| `mag` | magnetic state | `nm`, `fm`, `afm`, `frs` (random-sign start) |

Examples:
```
r0-el-Cr54-bcc-eq-afm
r0-el-Hf54-hcp-eos-p010-nm
r0-bin-W27Cr27-sqs01-eq-afm
r0-bin-W27Cr27-rnd03-eos-m020-fm
r0-ter-W18Ta18Cr18-sqs01-rat01-nm
r0-hea-W34Ta7Cr3V5Hf2Mo3-rnd01-strain-xy-p010-nm
r1-md-W40Ta6Cr4V4-hgn-T1500-s0420-fm
```
- Signed numbers use `p` and `m`, never `+`, `-` or `.`.
- Names use only `[A-Za-z0-9-]`, so they are valid directory names and Slurm job names.
- The generator rejects a duplicate `frame_id`, both within the round and against every other
  round's `manifest.json`. It also checks that the formula in the name matches the atoms of the
  structure and follows the element order.

### Rules that keep runs independent and traceable
1. A run directory is written only by its own calculation. No two runs share `tmp/`; each `pw.x`
   gets its own `outdir`.
2. `result.json` stores the SHA-256 of the input structure (numbers, positions, cell, pbc, k-mesh)
   and of the QE settings.
   - `near_equilibrium_qe.py label` skips a run whose fingerprints match.
   - With `--refuse-stale`, which the round job script always passes, `label` stops rather than
     rerun a directory that holds a result with other fingerprints. That directory must first
     move to `superseded/`.
   - The generator writes `runs/<frame_id>/structure.extxyz` once. A rebuild that would change an
     existing run's structure is refused.
3. `manifest.json` records the engine commit of the generator, the random seed and, from round 1
   on, the parent: checkpoint, trajectory, temperature and step.
4. Each sbatch script and its Slurm log are kept in `round-N/jobs/`.
5. Nothing is deleted or moved by hand. Superseded runs go to `superseded/` with a note.
6. Nothing is submitted without the user's approval.

## 4. How each round is run

The labelling path is `scripts/datasets/near_equilibrium_qe.py` (`label` → `collect`), run
through `deployments/lux/jobs/job-finetune-round-lux.sh <round_dir>`.

Resources and placement:
- Lux, 24 h jobs of N nodes (8 for round 0), 8 GPUs per node, `--exclusive`.
- The job runs one `label` process per node. That process places 8 frames at a time on its
  node's GPUs, each with 1 GPU, 1 MPI rank, 1 k-point pool and 4 OpenMP threads. Each frame is an
  srun step pinned to the node (`--host`).
- Node k of a job labels shard `SHARD_BASE + k` of `SHARD_TOTAL`, i.e. frames i, i+n, … of
  `structures.extxyz`. The generator puts the pilot frames first, then 0a, then 0b, so every
  shard starts with them.
- All round-0 cells have 54 atoms, so only the GPU build is used.

Chaining, checkpoints and logs:
- Jobs with the same `SHARD_BASE` are chained with `--dependency=afterany`. Checkpoint/restart is
  always on in this script (margin 900 s). If Slurm did not export `SLURM_JOB_END_TIME`, the
  script derives it from `squeue`.
- A frame stopped at the job end is resumed by the next job of its chain. Finished frames are
  skipped. A chain link with nothing left to do exits after its fingerprint checks.
- Each job copies its batch script into `round-N/jobs/` and writes there its QE settings file
  (`qe-gpu-<job>.yaml`), the Slurm log and one log per shard.
- A round is finished when every frame has a complete `result.json`. `collect` then reports no
  missing, failed or stale frames.

Moments:
- `result.json` stores `magnetic_state` and the per-site moments `magmoms_muB` that QE printed.
- `collect` puts them on the frame's calculator as `magmoms`, which the HydraGNN magnetic inputs
  and loss read (`backends/mlip/hydragnn_magnetic.py`).
- NM (`nspin 1`) frames get exactly zero moments. A magnetic model refuses frames without moments.

Per round:
1. **Build:** run the generator for the round, using its own seed. It writes into `round-N/`.
2. **Label:**
   - The pilot runs first.
   - Then the round's sets are submitted as sharded jobs, after approval.
   - Each job's sbatch script and log go to `round-N/jobs/`.
3. **Collect:** run `collect` over `round-N/runs/`, which gives the training frames with energy,
   forces, stress, `magmoms` and the `qe_settings_sha256` of the settings they were computed with.
4. **Training set:** `scripts/datasets/finetune_training_set.py build --round
   round-N/labelled.extxyz round-N/manifest.json` (once per round so far)
   `[--validation-sets …] --moment-head --out training/ft<N>`. This campaign always builds with
   `--moment-head` (its model is the moment-head variant, step 5). With `--moment-head` the duplicate
   key includes the starting moment directions, so an FM/AFM start that collapsed to zero is kept
   as a sample beside the NM label of the same geometry. The fine-tune job refuses magnetic
   variant 2 on a set built without it. Labels in both splits are kept in validation only.
   It writes:
   - `train.extxyz` and `validation.extxyz`, each with a dataset sidecar whose method signature
     is the shared `qe_settings_sha256` (mixed settings are refused);
   - the elemental reference manifest (`references/`);
   - `physics-reference.yaml` and `eval-crystals.txt`: the references' QE `a`, `c/a` and `B`, and
     the `mlip_physics_eval.py` crystal specs in the same magnetic state (Cr `afm=M`).
5. **Fine-tune:** `deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh` with
   `FT_DATA=training/ft<N>`:
   - `finetune_hydragnn_newhead` from branch-7 (`newhead.json` with `head_index: 7`);
   - formation-energy labels, node-sum readout, energy, force and stress loss;
   - variants `name:stress_weight:magnetic`. Magnetic 2 trains the moment-size head (section 6,
     *Moment-size head*) on top of the moment inputs (`FT_MAGNETIC_ELEMENTS=Cr`, cutoff 4.5 Å).
     **The W–Ta–Cr–V–Hf–Mo campaign's model is a magnetic-2 variant** (user's decision,
     2026-12-06): it is the model that every later round samples with, that later rounds
     fine-tune from, and that the campaign uses. Magnetic 0, the control without moments, is
     still trained beside it; magnetic 1 (moment inputs, sizes not predicted) is not used for
     this campaign. A later round starts the magnetic-2 variant from the previous magnetic-2
     model (`FT_INIT`) and the control from the previous magnetic-0 control or the GFM
     (`FT_CONTROL_INIT`): a fine-tune without magnetic flags inherits the initializer's moment
     inputs and head, so the job refuses a magnetic-0 variant whose initializer has them. The
     same settings for active-learning fine-tunes: `examples/mlip/hydragnn-walloy-moment-head.yaml`
     (node-sum readout; stress weight 1.0, the unit weight of the normalised loss, which
     scales energy, force and stress residuals to O(1) and weights energy and forces at 1);
   - `FT_DRY_RUN=1` runs one forward and loss per variant first;
   - trained on all rounds so far.
6. **Check:**
   - After round 0: the entry check.
   - After round 1: the held-out higher-order check.
   - After round 2: the full qualification gate.
   - Results are written to the round's README and to this document's history.
   - The job evaluates each model with `mlip_physics_eval.py` on `eval-crystals.txt`, against both
     `pbe.yaml` and the round's QE `physics-reference.yaml`. Magnetic variants are gated with
     `benchmarks/refractory_physics/gate-magnetic.yaml`: Cr is evaluated AFM, so its PBE B and
     C_ij (AFM values) are gated, and its NM PBE lattice constant is not. The other variants are
     gated with `gate.yaml`.

## 5. Calculations per round

Cost basis:
- An NM 54-atom alloy frame at 3×3×3 measured about 3.7 GPU-h on Lux: 14 irreducible k-points,
  about 47 SCF iterations of about 280 s each.
- At 4×4×4 that is about 10 GPU-h, using the 2.8× SCF cost ratio measured on W.
- Spin-polarized frames are assumed to cost about 2× NM (not yet measured).

"QE calcs" counts every magnetic state separately; the number of spin-polarized calcs is in
parentheses.

### Pilot (before round 0)

| Content | QE calcs | ≈ GPU-h |
|---|---|---|
| One Cr binary SQS in NM/FM/AFM; one random ordering; one ternary; Cr reference in NM/FM/AFM; one Cr-free binary also at 6×6×6 (checks the 4×4×4 energy, forces and stress) | 20 | ~300 |

The pilot frames are round-0 frames, so their results are reused (`round-0/pilot.txt`):
- `W27Cr27` SQS and random ordering, `W18Ta18Cr18` SQS and `Cr54`, each at V₀ in NM, FM and AFM;
- `W27Mo27` SQS, `W54` and HCP `Hf54` at V₀, NM;
- `W27Cr27` SQS at ±2 % in AFM;
- `W53Cr1` in NM and FM.

The 6×6×6 check frame `r0-bin-W27Mo27-sqs01-k666-nm` is in `pilot-checks.extxyz` and is not
training data. The generator puts the pilot first in `structures.extxyz`, so every shard runs it
in its first job. It is not a separate gate: the rest of round 0 runs behind it, and its results
are reviewed while round 0 continues.

The pilot:
- measures the real 4×4×4 and spin-polarized costs and the SCF iteration counts;
- checks that AFM starts stay AFM;
- checks the naming, manifest and fingerprint rules on real runs.

### Round 0: geometric sampling, no MLIP

The binaries → sparse ternaries → higher-order sequence follows Lupo Pasini et al.,
*Comput. Mater. Sci.* (2025). The earlier Nb–Ta–V and Ta–V data are not used.

| ID | Set | Structures | Frames per structure | QE calcs (spin-pol.) | ≈ GPU-h |
|---|---|---|---|---|---|
| 0-A | Elemental references: BCC W, Ta, Mo, V, Cr, Hf + HCP Hf | 7 | EOS 7, elastic 4 (6 for HCP), rattles 6 | 155 (34) | 1,100 |
| 0-B | Element phonon/QHA references | 7 | ±0.01 Å displacements at 5 volumes (10; 20 for HCP) | 80 (10) | 450 |
| 0-C | Magnetic screen: other elements + Cr-free binaries at x = 0.5 | 15 | 1 (V₀, FM) | 15 (15) | 310 |
| 0-D | Binary SQS: 15 pairs × 5 compositions (1/54, ¼, ½, ¾, 53/54) | 75 | EOS 5 + 2 rattles; +4 elastic at x = ½ | 940 (355) | 13,400 |
| 0-E | Binary random orderings: 2 per composition at ¼, ½, ¾ | 90 | V₀ + 1 rattle | 300 (120) | 4,300 |
| 0-F | Ternary SQS: 20 triples × 4 compositions | 80 | V₀ + 1 rattle; equiatomic ±1 % EOS | 400 (200) | 6,200 |
| 0-G | Ternary random orderings: 1 per composition | 80 | V₀ + 1 rattle | 320 (160) | 5,000 |
| 0-H | Frustration check: random-sign start on Cr SQS at V₀ | 60 | 1 | 60 (60) | 1,250 |
| 0-I | QE relaxations of the x = ½ binary SQS (exact ΔH) | 15 | full relaxation | 15 relaxations | 1,100 |
| | **Round 0 total** | | | **~2,270 + 15 relaxations** | **~33,100 (~4,100 node-h)** |

Generated by `scripts/datasets/finetune_round0.py build` (master seed 20261205; every
structure has its own seeded stream). The counts above are those of the generated round. Cells
are 54 sites, 4×4×4, at the Vegard constant of section 2. HCP Hf is the 3×3×3 cell of a = 3.2027,
c = 5.0649 Å.

| Set | Variants (name → geometry) |
|---|---|
| 0-A | `eos-m030`…`eos-p030` (and `eq`): isotropic linear strain −3…+3 % in 1 % steps; `strain-xx-p010/m010`, `strain-yz-p010/m010` (Voigt, shear as engineering strain), HCP also `strain-zz-±`; `rat01`…`rat06`: Gaussian rattles σ = 0.02, 0.02, 0.05, 0.05, 0.10, 0.10 Å. Cr runs NM, FM and AFM |
| 0-B | `disp-v<k>-a<nn>`: atom 0 moved by ±0.01 Å along x (HCP also z) at linear strains −2, −1, 0, +1, +2 % (v1…v5). Cr AFM only, others NM |
| 0-C | `eq`, `fm` with +0.1 on every atom: BCC W, Ta, V, Hf, Mo and the ten Cr-free x = ½ SQS |
| 0-D | first-element count 1, 14, 27, 40, 53 of each pair in the element order. Counts 1 and 53 are a single substitution (`sub01`); the others are SQS (`sqs01`, Warren–Cowley α = 0 in shells 1 and 2, greedy swap search, 20,000 attempts). `eos-m020`…`eos-p020` (and `eq`), `rat01`, `rat02` (σ = 0.05 Å); at x = ½ also the four strains of 0-A |
| 0-E | `rnd01`, `rnd02`: random orderings at counts 14, 27, 40; `eq`, `rat01` |
| 0-F | SQS (α = 0 for all three pairs, shells 1 and 2) at 18/18/18, 28/13/13, 13/28/13, 13/13/28; `eq`, `rat01`; equiatomic also `eos-m010`, `eos-p010` |
| 0-G | `rnd01` at the 0-F compositions; `eq`, `rat01` |
| 0-H | `frs` (random-sign start) at `eq` on the 0-D Cr cells with more than one Cr and the 0-F Cr ternaries |
| 0-I | `finetune_round0.py relax`: vc-relax (`cell_dofree 'all'`, forces 1e-4 Ry/bohr, energy 1e-5 Ry, pressure 0.2 kbar) of each x = ½ SQS. It starts from the `eq` frame of lowest energy among NM, FM and AFM (Cr-free: NM and the 0-C FM). It runs only once those frames are complete. The run is named `r0-bin-<formula>-sqs01-relax-<mag>` |

A 54-site cell admits only discrete α values. The SQS search reaches |α| ≤ 0.021 (one step) for
every pair and shell. 114 of the 125 SQS cells stay above the objective tolerance 1e-4 for that
reason; `manifest.json` records each cell's α values.

Order:
1. **0a** = A + B + C + D + I, about 16,400 GPU-h. It is first in every shard. Fine-tune on it,
   then measure the error on ternaries the model has not seen.
2. **0b** = E + F + G + H, about 16,700 GPU-h. It is labelled right after 0a in the same jobs.

**Run record.** The record is kept in `round-0/README.md` and `round-0/jobs/submitted.tsv` under
the dataset root, and `round-0/jobs/submit-round0.sh` is the submission script.

The first submission, at be4c9f6b, was jobs 462355–462410:
- Smoke stage 1 (462355) ran on Lux at 4×4×4. The W₂ NM, Cr₂ FM and Cr₂ AFM cells converged.
  The 54-atom W27Cr27 AFM cell stopped at `max_seconds` 2677 with `tmp/pwscf.save`.
- The smoke check then failed on two checker bugs: the smoke frames had no `family`, and the
  zero moments of the NM run were refused. Both are fixed in 7f66f0de and d993d883.
- 462356–462410 had not started and were cancelled. The stage-1 check passes on 462355's
  outputs.

The second submission, at d993d883, used 4×4×4 and 100/1200 Ry:
- Smoke stage 2 (462487) resumed at SCF iteration 15 and k-point 15 and passed.
- Label chains 462488–462535, relaxations 462536–462539 and the 6×6×6 check 462540–462541 were
  held for the k-point and cutoff checks, then cancelled. The owner's 180/2160 and 6×6×6 decision
  superseded them.

The current round is at the owner's settings: 6×6×6 on the 54-atom cells, 180/2160 Ry, MV
0.010 Ry, conv_thr 1e-9 and electron_maxstep 300. Its dataset root is
`runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/`. The submission scripts are kept in
`scripts/datasets/round0/` as the record of the run.
- **Submission, 2026-12-05 19:35 EST, at bc1a8f58** (job worktree `matsim-agents-round0-k666`,
  `submit-round0.sh`). It was jobs 463562–463663:
  - 16 label groups of 8 nodes, each a chain of six 24 h links (TimeMin 4 h);
  - four 15-node relax links;
  - the 8×8×8 check frame, 463662–463663, which completed.
  - The smoke tests were not re-run.
- **Move onto the segment cap, 2026-12-06 00:01 EST** (user's go; `resubmit-round0-segcap.sh`).
  - Link 1 of every group was running and was kept: 463562 + 6g, for g = 0…15.
  - The 84 pending jobs were cancelled: label links 2–6 and relax links 1–4.
  - They were resubmitted with the same chain shape, nodes, time and environment, from job
    worktree `matsim-agents-round0-seg`. That worktree is detached at 844b89dc (#148) and is never
    edited.
  - Label links 2–6 of group g are 464409 + 5g … 464413 + 5g, chained `afterany` on the running
    link. Relax links 1–4 are 464489–464492.
  - The QE settings fingerprint and the pristine `pw.in` are the same at bc1a8f58 and 844b89dc.
    Frames that link 1 stops at its job-end checkpoint therefore resume in link 2, and finished
    labels are kept.
  - Only links 2–6 run with 3,600 s segments. Link 1 runs one segment up to the job end.
  - The script logs the kept and cancelled ids in a `# resubmission` line in
    `round-0/jobs/submitted.tsv`.
- **Status, 2026-12-06 00:50 EST:**
  - 470 of 2,270 frames converged.
  - 7 frames ended without converging. Each was a silent single-rank death: no QE error message
    and not out of memory. An example is `r0-bin-Ta27Cr27-sqs01-strain-xx-p010-fm` (job
    463610, rank 3, rc 202, after 35 SCF iterations and 3,633 s).
  - No frame or node has failed twice so far.
  - `label` reruns these frames from the start in a later link, because no restart data exists
    mid-SCF.
  - The 7 frames are: `r0-bin-Cr1V53-sub01-rat02-fm`, `r0-bin-Ta1Cr53-sub01-eos-p020-fm`,
    `r0-bin-Ta27Cr27-sqs01-strain-xx-p010-fm`, `r0-bin-W14Cr40-sqs01-rat01-afm`,
    `r0-bin-W27Mo27-sqs01-rat02-nm`, `r0-el-Cr54-bcc-disp-v1-a02-afm` and
    `r0-el-V54-bcc-disp-v3-a01-nm`.

Measured speed: the spin-polarized 54-atom cell on one GPU takes about 150–190 s per SCF
iteration.

Observation to check on the pilot: both Cr₂ starts, FM and AFM, ended non-magnetic, with
energies equal to within 0.5 µeV. This is likely the 4×4×4 mesh of the 2-atom cell. The
pilot's Cr54 FM and AFM frames, whose k-spacing equals 12×12×12 on Cr₂, decide whether the
magnetic states survive at the round's settings.

#### Round-0 k-point and cutoff checks (2026-12-05, completed 2026-12-06)

The checks use the round-0 settings and code (d993d883, worktree `matsim-agents-checks`). The
scripts are in `scripts/datasets/round0_checks/`. Run directory:
`runs/hydragnn-finetune-WTaCrVHfMo-k444/checks/`. The comparison is written by
`compare_checks.py <checks dir>` to `checks/compare.json`. The first numbers below were read from
that file and from the `pw.out` files while 462921 and 462924 were still running. The final values,
from `compare.json` regenerated on 2026-12-06 after every check job had ended, are in
**Final values** at the end of this section.

These checks are the evidence behind the owner's decision (180/2160 Ry; 6×6×6 on 54-atom cells,
3×3×3 on 1,024-atom cells). That decision is final. The checks are not re-run and no further
cutoff, k-point, smearing or starting-magnetization checks are planned.

**Pseudopotentials.** On Lux, all ten UPF files in `pslibrary-1.0.0-pbe-paw` match
`SHA256SUMS`. The suggested minimum cutoffs in the UPF headers are the following (Ry):

| | W | Ta | Cr | V | Hf | Mo | Re | Os | H | He |
|---|---|---|---|---|---|---|---|---|---|---|
| wfc | 50 | 43 | 48 | 48 | 46 | 49 | 51 | 54 | 46 | 46 |
| rho | 475 | 264 | 457 | 645 | 264 | 306 | 274 | 268 | 221 | 203 |

100/1200 Ry clears all of them. In a cutoff scan, 60 Ry at density ratio 8 or 10 (480 or
600 Ry) and 80 Ry at ratio 8 (640 Ry) are below the V density minimum. Those points must not be
run.

**Cutoff, 140/1680 against 100/1200 Ry.** Two-atom element cells at 12×12×12, which is the
sampling of a 54-site cell at 4×4×4.

| Element | E(140) − E(100), meV/atom | max \|Δσ\|, GPa |
|---|---|---|
| W | −1.06 | 0.005 |
| Ta | −2.87 | 0.007 |
| Hf (hcp) | −3.36 | 0.026 |
| Mo | −4.23 | 0.178 |
| V | −4.82 | 0.166 |
| Cr (AFM, ±0.904 µB at both cutoffs) | −5.40 | 0.117 |

- The spread of the element offsets is 4.34 meV/atom. A shift common to all frames cancels in
  labels computed at one cutoff; the spread does not. It enters mixing and formation energies,
  scaled by the composition.
- What actually reaches a formation-energy label is the alloy offset minus the
  composition-weighted element offsets. Forces are zero by symmetry in the element cells, so the
  force effect of the cutoff is measured on the two alloy frames. Both are in **Final values**.
- Against the directive's proposed tolerances (1 meV/atom and 0.1 GPa against a denser
  reference; not yet approved): energy passes only for W, and stress fails for Mo, V and Cr.
- **User, 2026-12-05: "we cannot compromise the accuracy".** The tolerances are not relaxed to fit
  100/1200. If the alloy frames confirm the element result, the label cutoff is raised.
- 140/1680 has only been compared with 100/1200. Whether 140/1680 itself meets the tolerances is
  not known: that needs a denser reference (for example 180/2160) on the same cells. The
  replacement cutoff is chosen from that scan, not assumed.

**k-points, 4×4×4 and 6×6×6 against 8×8×8 (54 sites).**
- Converged so far:
  - W27Mo27 NM at 8×8×8 (35 SCF iterations);
  - the six-element SQS NM at 8×8×8 (92);
  - Cr54 rattled AFM at 4×4×4 (150) and 6×6×6 (118).
- Still running: Cr54 at 8×8×8, the reference for both Cr frames, and the SQS at 4×4×4 and
  6×6×6.
- The 6×6×6 W27Mo27 point is job 462540.
- First differences against 8×8×8 (2026-12-05 19:20 EST, 100/1200, degauss 0.010):

  | System | Mesh | ΔE (meV/atom) | ΔF max (meV/Å) | ΔF RMS (meV/Å) | Δσ max (GPa) |
  |---|---|---|---|---|---|
  | W9Ta9Cr9V9Hf9Mo9 SQS NM | 4×4×4 | 0.78 | 16.6 | 6.1 | 0.048 |
  | W9Ta9Cr9V9Hf9Mo9 SQS NM | 6×6×6 | 0.03 | 4.1 | 1.3 | 0.035 |
  | W27Mo27 NM | 6×6×6 | 1.12 | 3.4 | 1.3 | 0.017 |

  - The SQS force RMS at 8×8×8 is 741 meV/Å: the frame sits on ideal bcc sites and is not
    relaxed.
  - At 4×4×4 the six-element SQS fails the 5 meV/Å force rule, on both the max and the RMS
    difference. 6×6×6 passes it.
  - The SQS energy and stress at 4×4×4 are within 1 meV/atom and 0.1 GPa.
  - Wall time on one node: SQS 4×4×4 25 min, 6×6×6 51 min, 8×8×8 106 min.
  - Still running: W27Mo27 at 4×4×4, and Cr54 at 8×8×8 (the reference for both Cr54 meshes;
    its SCF is slow).
  - Changing the round-0 mesh (4×4×4 to 6×6×6, roughly 2–3× the label cost) is the owner's
    decision. Round 0 stays on hold.
- `compare_checks.py` before 2026-12-05 19:20 EST compared every mesh with 8×8×8 against itself
  (a leftover loop variable), giving zeros. No numbers from it were recorded; fixed in the same
  commit as this table.

**Final values (2026-12-06).** These come from `checks/compare.json`, regenerated after every check
job had ended with `.venv/bin/python -I compare_checks.py .`. All values are at 100/1200 Ry and
degauss 0.010 Ry unless stated.

Cutoff, 140/1680 against 100/1200 Ry, on the 54-atom alloy frames at 4×4×4, NM:

| Frame | ΔE (meV/atom) | ΔF max (meV/Å) | ΔF RMS (meV/Å) | Δσ max (GPa) | Formation offset (meV/atom) |
|---|---|---|---|---|---|
| W27Mo27 sqs01 | −2.64 | 0.35 | 0.12 | 0.090 | 0.002 |
| W9Ta9Cr9V9Hf9Mo9 sqs01 | −3.59 | 0.56 | 0.18 | 0.075 | 0.030 |

- The formation offset is the alloy offset minus the composition-weighted element offsets.
- The cutoff shift is almost all common to the alloy and its elements. The stress shift reaches
  0.09 GPa.

k-points against 8×8×8 on the 54-atom cell:

| System | Mesh | ΔE (meV/atom) | ΔF max (meV/Å) | ΔF RMS (meV/Å) | Δσ max (GPa) | Δm max (µB) |
|---|---|---|---|---|---|---|
| W27Mo27 eq NM | 4×4×4 | −1.34 | 12.2 | 3.8 | 0.115 | — |
| W27Mo27 eq NM | 6×6×6 | 1.12 | 3.4 | 1.3 | 0.017 | — |
| W9Ta9Cr9V9Hf9Mo9 SQS NM | 4×4×4 | 0.78 | 16.6 | 6.1 | 0.048 | — |
| W9Ta9Cr9V9Hf9Mo9 SQS NM | 6×6×6 | 0.03 | 4.1 | 1.3 | 0.035 | — |
| Cr54 rattled 0.05 Å AFM | 4×4×4 | −0.76 | 15.5 | 5.5 | 0.149 | 0.006 |
| Cr54 rattled 0.05 Å AFM | 6×6×6 | −0.33 | 5.0 | 2.0 | 0.029 | 0.007 |

- 4×4×4 fails the 5 meV/Å force rule on all three systems.
- 6×6×6 passes it on the two NM frames. It is at the limit on Cr54 AFM (max 5.04 meV/Å).
- Wall time of the 8×8×8 references on one node: W27Mo27 58 min, SQS 106 min, Cr54 74 min.

**SCF behaviour seen in the checks.**
- The Cr54 AFM frames need 118–150 SCF iterations at `mixing_beta` 0.3. 150 is close to the
  200-step limit. The accuracy plateaus near 1e-3 Ry for several tens of iterations before
  falling.
- The moments hold at about 0.88 µB per Cr with near-zero net moment.
- Cr54 at 8×8×8 takes about 140 s per iteration on 8 GPUs.

**Job history.**
- The 100/1200 element job 462923 hit its 1 h limit. QE stopped at `max_seconds` with `JOB DONE`
  and a restart file. Cr₂ AFM had reached 1.7e-2 Ry after 7 iterations and V₂ 7e-7 Ry after 14.
- The continuation 462998 resumed both with `restart_mode='restart'` and converged them, V₂ in
  544 s and Cr₂ in 687 s.
- In the first job, Cr₂ took about 300 s per iteration. After the restart it took about 30 s.
  The cause was not investigated.
- Lesson: one GPU per 2-atom cell at 12×12×12 needs more than 1 h. A failure caused by the time
  limit is not an SCF failure.

**Batch 2: denser cutoff reference and smearing scan (submitted 2026-12-05 18:53 EST).**

| Set | Frames | Setting | Jobs (l1, continuation) |
|---|---|---|---|
| `ecut180/` | the six 2-atom element cells at 12×12×12 | 180/2160 Ry | 463341, 463342 |
| `ecut180-alloy/` | W27Mo27 sqs01 eq NM at 4×4×4, 8 GPUs | 180/2160 Ry | 463343, 463344 |
| `smear0005/`, `smear0020/` | the element cells | degauss 0.005 and 0.020 Ry, at 100/1200 | 463345–463348 |
| `smear0005-cr54/`, `smear0020-cr54/` | Cr54 rat03 AFM at 4×4×4, 8 GPUs | degauss 0.005 and 0.020 Ry | 463349–463352 |

- The user approved the batch with "get them done and submitted immediately".
- Scripts: `build_checks2.py` and `submit-checks2.sh`. The frames are copied unchanged from
  `ecut100/` and `kpts/`, so their extxyz headers are identical and `checks2.json` records the
  fingerprints.
- Same worktree, job script and QE settings (d993d883). Only the cutoff or the smearing changes.
- `compare_checks.py` reports 100/1200 and 140/1680 against 180/2160 in `ecut180`, and each
  smearing against the 0.010 Ry result in `smearing`.
- Worst case if every job ran to its limit: 44 node-hours. Continuations exit within minutes
  when the first job has finished every frame.
- Not yet submitted:
  - the k-point recheck at the final cutoff, which waits for the cutoff choice;
  - the six-element SQS at 180/2160, to be added only if its 140/1680 force differences are
    large.

**Batch 3: Cr starting-magnetization sensitivity (submitted 2026-12-05 19:02 EST).**

QE `starting_magnetization` is a fraction of the valence charge. For Cr (z_valence 14) the
round-0 value ±0.10 is about 1.4 μB per site, already above the converged commensurate AFM
moment (about 0.9 μB). Labels are classified by their final moments, so the check is whether the
final state depends on the starting magnitude. The user asked for 0.05 (about 0.7 μB) and 0.30
(about 4.2 μB, near the largest physically possible moment).

| Set | Frames | Starting magnetization | Jobs (l1, continuation) |
|---|---|---|---|
| `startmag005/` | Cr54 bcc eq and rat03, FM and AFM, at 4×4×4 | ±0.05 | 463383, 463384 |
| `startmag010/` | the same four | ±0.10 (reference) | 463385, 463386 |
| `startmag030/` | the same four | ±0.30 | 463387, 463388 |

- Scripts: `build_checks3.py` and `submit-checks3.sh`. The positions, cells and frame ids are
  those of `round-0/structures.extxyz`. Only the `qe_start_mag` array is rescaled, with its
  signs (FM all +, AFM the round-0 pattern) kept. `checks3.json` records the fingerprints.
- Run from worktree `matsim-agents-checks3`, detached at 71ce33d5 (electron_maxstep 300). The
  QE code and settings are otherwise those of batches 1–2: 100/1200, degauss 0.010, conv_thr
  1e-9.
- The ±0.10 runs are repeated from this commit, so all three magnitudes share one SCF limit.
  The batch-1 result for rat03 AFM (`kpts/`, maxstep 200) is compared with it as a
  cross-check (`010_vs_batch1`); the two should agree to the SCF tolerance.
- Each set uses 4 nodes, one frame per node on 8 GPUs; the batch-1 Cr54 AFM frame took 59 min.
- `compare_checks.py` reports, in `startmag`, 0.05 and 0.30 against 0.10 for energy, forces,
  stress and moments, plus each run's final magnetic state, mean |m| and total moment.
- If a magnitude reaches a different final state (for example FM collapsing to NM, or a
  lower-energy state), that result goes to the owner. The round-0 starting values are not
  changed without approval.

**Results of batches 2 and 3 (read from `checks/compare.json` on 2026-12-06).** Batch 2 has
finished except continuation 463342; every `ecut180/` frame has converged. In batch 3, 463383
and 463387 (0.05 and 0.30) were still running, and only rat03 FM was missing from them.

*Cutoff against 180/2160 Ry* (2-atom element cells at 12×12×12; ΔE = E(lower) − E(180)):

| Element | 100/1200: ΔE (meV/atom) | max \|Δσ\| (GPa) | 140/1680: ΔE (meV/atom) | max \|Δσ\| (GPa) |
|---|---|---|---|---|
| W | 1.34 | 0.01 | 0.28 | 0.00 |
| Ta | 3.51 | 0.02 | 0.65 | 0.01 |
| Hf (hcp) | 4.81 | 0.08 | 1.45 | 0.05 |
| Mo | 6.07 | 0.19 | 1.84 | 0.01 |
| V | 5.99 | 0.19 | 1.16 | 0.02 |
| Cr (AFM) | 6.24 | 0.11 | 0.83 | 0.01 |

- The element-offset spread is 4.89 meV/atom at 100/1200 and 1.56 meV/atom at 140/1680. It is
  consistent with batch 1: E(140) − E(100) = 1.84 − 6.07 = −4.23 meV/atom for Mo, as measured.
- 140/1680 passes 0.1 GPa but not 1 meV/atom: its spread is 1.56, and Hf, Mo and V each exceed
  1 meV/atom. This supports 180/2160 over 140/1680.
- 180/2160 was not compared with a denser cutoff. It is the owner's decision, and no further
  cutoff checks are planned.
- The W27Mo27 force reference at 180/2160 has converged, but the 100/1200 and 140/1680 runs of
  that frame have not, so it has no comparison yet.

*Smearing against 0.010 Ry* (MV, 100/1200; 2-atom cells at 12×12×12, Cr54 rat03 AFM at 4×4×4):

| degauss | ΔE range, elements (meV/atom) | max \|Δσ\| (GPa) | Cr54 rat03 AFM: ΔF max / RMS (meV/Å) | ΔE (meV/atom) | ΔM max (µB) |
|---|---|---|---|---|---|
| 0.005 | −0.57 (V) to +0.45 (Hf) | 0.15 (V) | 12.4 / 3.8 | −0.10 | 0.02 |
| 0.020 | −0.65 (Mo) to +2.47 (Ta) | 0.50 (Cr) | 26.7 / 9.7 | 1.65 | 0.07 |

- 0.020 Ry is ruled out on energy, stress and forces.
- Between 0.005 and 0.010, energy agrees within 1 meV/atom. Two values exceed the tolerances: the
  V₂ stress (0.15 GPa against 0.1) and the Cr54 force (12.4 meV/Å max against 5).
- These runs are not at production k-points: the 2-atom cells used 12×12×12 and Cr54 used
  4×4×4, while every 54-atom production frame uses 6×6×6. At a fixed mesh, the difference
  between two smearings includes k-sampling error
  that the larger smearing hides. These numbers therefore do not measure the smearing error at
  the production meshes.
- MV 0.010 Ry is the owner's decision and is used by round 0. No smearing check at production
  settings is planned.
- These are not run-to-run noise. The batch-3 repeat of Cr54 rat03 AFM at ±0.10 reproduces the
  batch-1 run exactly: ΔE, ΔF, Δσ and ΔM are all 0.0.

*Starting magnetization* (Cr54, 4×4×4, 100/1200; ±0.05 and ±0.30 against ±0.10):
- On bcc eq AFM, bcc eq FM and rat03 AFM, ΔE is 0.00 meV/atom, ΔF max ≤ 0.19 meV/Å and ΔM ≤
  0.0004 µB. The final state does not depend on the starting magnitude.
- AFM converges to a mean |m| of 0.904 µB (eq) and 0.801 µB (rat03), with a total moment ≤
  0.03 µB.
- Every FM start that converged (bcc eq FM at ±0.05, ±0.10 and ±0.30; rat03 FM at ±0.10) ended
  in a nonmagnetic solution, with mean |m| ≤ 0.0004 µB. The result
  still carries `magnetic_state: fm`, its starting label. This is the collapsed-start case that
  `finetune_training_set.py build --moment-head` keeps as a separate sample.
- rat03 FM at ±0.05 (463383) and ±0.30 (463387) did not converge: both hit `electron_maxstep`
  300 after about 6,800 s, with the estimated SCF accuracy stuck between 1e-8 and 3e-7 Ry
  (conv_thr 1e-9). At the last iteration their absolute magnetization was 0.02 and 0.27 µB/cell.
  From ±0.10 the same frame converged in 207 iterations, to 0.02 µB/cell.
  - Their final magnetic state is unknown: an unconverged SCF does not establish one, and these
    two starts give no evidence for or against a different final state.
  - A run that ends at `electron_maxstep` is checkpointed as `done`, not `stopped`. The next
    link therefore reruns it from scratch with the same input and does not continue from its
    saved state.
  - The second links (463384, 463388) were rerunning the frame from scratch. They were cancelled
    on 2026-12-05 after about 1 h 22 min, before converging, so the check ends here.

*Round-0 k-point check at production settings* (`r0-bin-W27Mo27-sqs01`, eq, NM, 180/2160;
job 463662, `k666-e180/round-0/runs/`). The positions, cell and QE settings are identical to the
round-0 label; only `kpts` differs.

| Mesh vs 8×8×8 | ΔE (meV/atom) | ΔF max / RMS (meV/Å) | max \|Δσ\| (GPa) |
|---|---|---|---|
| 6×6×6 | 1.12 | 3.41 / 1.35 | 0.017 |

This agrees with the same comparison at 100/1200 (1.12, 3.4 / 1.3, 0.017), so the k-point error
does not depend on the cutoff. Forces and stress are within tolerance. Energy is 0.12 meV/atom
above 1 meV/atom, as already measured before the owner's 6×6×6 decision.

**Settings that differ from the 2026-12-05 DFT implementation directive.**
- The directive gives provisional values of `conv_thr` 1e-7, `mixing_beta` 0.1 and
  `electron_maxstep` 150.
- The dataset uses 1e-9, 0.3 and 200 (section 2).
- The checks deliberately keep the dataset values, so that they test the labels actually
  produced. Reconciling the two sets is open.

**Cell size and composition.**
- `science.structures.composition.apportion_composition` is on branch
  `alloy-composition-apportionment`, ee3d83dc.
- With it, the campaign target (W 62.5, Ta 12.5, Cr 6.25, V 9.375, Hf 3.125, Mo 6.25 at.%) is
  exact only on multiples of 32 sites.
- A 54-site cell gets W34 Ta7 Cr3 V5 Hf2 Mo3, which is off by up to 0.69 at.%. So a 54-vs-128
  comparison at the target mixes a composition change into the size effect.
- The round-0 frames are binaries and equiatomic cells, not the target. This matters for round
  2-A and for any 54-vs-128 test.

**Fine-tune 1.** HydraGNN with magnetic inputs, trained on formation-energy labels. Before it may
drive round 1 it must pass the entry check:
- lattice constants within 1 %;
- no imaginary phonons;
- B and C_ij within the gate tolerances;
- ΔH within tolerance against the 0-I relaxations.

**Fine-tune 1 on the partial round 0 (2026-12-08).** Data: the 1,460 round-0 frames converged by
then (`training/ft1-partial-20261208`, built with `--moment-head`, no held-out sets; 1,314
train / 146 random validation). Start: BEST6 branch-7, node-sum readout, SiLU, unfrozen.
- Learning rate. At 1e-4 (60 epochs) the loss spiked from the end of warmup on and never beat
  epoch 1 (val 2.62 against about 3 for a constant model). At 150 epochs the best validation
  loss was 0.087 at 3e-5, 0.091 at 1e-5 and 0.284 at 3e-6 (magnetic 2). The job default is now
  3e-5 and 150 epochs (#171).
- Best model (magnetic 2, 3e-5): validation RMSE 6.2 meV/atom, 0.136 eV/Å, 0.29 GPa,
  0.06 µB. The magnetic-0 control: 11.6 meV/atom, 0.148 eV/Å, 0.61 GPa.
- Entry check: **not passed**, by either variant. `a` and `B` of BCC W, Mo, Ta and V agree with
  the QE references within 0.1 % and 1 %. The shear response does not: C11 is low and C12 high
  (W: C11 − C12 = 67 GPa against 326 GPa PBE), the elastic fit does not converge, and the
  phonon and QHA checks fail. Cr (AFM) and HCP Hf come out mechanically and dynamically unstable;
  Hf `a` is 1.1 % short.
- Reading: the data constrains volume and composition, not shear at fixed volume. The frames
  that do (0-A strains at ±1 %, 0-B displacements) are about 200 of 1,460.
- Loss-weight sweep (`ft1-partial-20261208-weights`, job 470287, 2026-12-08). Eight magnetic-2
  variants, force weight 1, 3, 10 × stress weight 1, 3, 10 without (10, 1), 3e-5, 150 epochs,
  one GPU each. Score: each term's validation RMSE at the best epoch over its epoch-1 value,
  averaged over energy, forces, stress and moments (the weighted totals differ in scale).

  | Force × stress | Status | Score | W C11 − C12 | Mo C11 − C12 | Ta C11 − C12 | V C11 − C12 | W C44 | V C44 |
  |---|---|---|---|---|---|---|---|---|
  | PBE | | | 326 | 313 | 105 | 123 | 147 | 22 |
  | 1 × 1, earlier job | trained | 0.145 | 67 | 33 | 23 | 59 | 149 | 86 |
  | 3 × 1 | trained | 0.134 | 90 | 74 | 33 | 72 | 181 | 93 |
  | 10 × 3 | trained | 0.139 | 133 | 117 | 38 | 62 | 171 | 96 |
  | 3 × 3 | trained | 0.145 | 76 | 53 | 20 | 44 | 159 | 79 |
  | 10 × 10 | trained | 0.158 | 104 | 68 | 19 | 44 | 183 | 104 |
  | 1 × 1, 1 × 3, 1 × 10, 3 × 10 | diverged (best epoch 5–11 of 150) | 0.76–0.95 | | | | | | |

  Elastic constants in GPa against PBE (`benchmarks/refractory_physics/pbe.yaml`).
  - No variant passes the entry check; every element fails in every variant.
  - A higher force weight doubles C11 − C12 of W and Mo (10 × 3) but leaves it at 40 % of PBE,
    and raises C44, which was already high. Re-weighting does not supply the shear response the
    data lacks.
  - The 1 × 1 variant has the settings of the earlier run that trained (val 0.063, best epoch
    147). Here it diverged, as did 1 × 3, 1 × 10 and 3 × 10; 10 × 10 trained. At
    3e-5 the fine-tune is at the edge of stability: identical settings train in one job and
    diverge in another. The HPO agent now scores per term, rejects diverged, unstable and
    serialized trials, and runs a baseline in every job (ai4science-studio 9d3f59b).
- Next step: data, not weights. Strain-only QE frames for C11 − C12 and C44 per element (at
  about ±0.5 % and ±1 %), and displacement frames for Cr (AFM) and HCP Hf. The next fine-tune
  uses 1e-5 or a longer warmup, with a baseline run in the same job.

### Round 1: sampling driven by HydraGNN

- HydraGNN relaxes the cells and runs NPT MD at 300, 1000 and 1500 K, with Cr moments as inputs.
- QE labels only frames sampled from the trajectories, at a fixed interval and with per-category
  quotas.

| ID | Set | Structures | Frames for QE | QE calcs | ≈ GPU-h |
|---|---|---|---|---|---|
| 1-A | MD on all round-0 SQS and random cells | 325 | 2 (300 and 1500 K) | ~1,000 | 14,600 |
| 1-B | Finer binary grid: x = ⅛, ⅜, ⅝, ⅞ | 60 | 6 (2 per temperature) | ~600 | 8,700 |
| 1-C | Quaternaries, quinaries, senary and campaign composition; half held out | 46 | 6 | ~830 | 14,300 |
| 1-D | Defects: vacancy, divacancy, ⟨111⟩ crowdion/dumbbell in W, W-rich binaries and the alloy | 30 | relaxed + 2 MD frames | ~240 | 3,900 |
| 1-D0 | Defects, unrelaxed (built with round 0, `round-0-def`): vacancy, 1NN and 2NN divacancy, ⟨111⟩ and ⟨110⟩ dumbbells in BCC W, the five W40X14 SQS of 0-D and the 54-site campaign alloy | 35 | unrelaxed + 1 rattle (0.05 Å) | 110 | — |
| | **Round 1 total** | | | **~2,700** | **~41,500 (~5,200 node-h)** |

**Fine-tune 2**, then the held-out higher-order check.

### Magnetic moments in HydraGNN MD (rounds 1–2 and the campaign)

Approved by the user on 2026-12-05. The MD sets only the moment **directions**. The moment-size head
(section 6, *Moment-size head*) predicts the **sizes** at every step from the current geometry, so
they follow volume, chemistry and neighbours. The model never chooses directions itself: it was
trained only at self-consistent moments for the imposed directions, not on dE/dm, so minimizing
the energy over the directions is not defined for it.

- **Below the Néel temperature** (bcc Cr: T_N = 311 K, `benchmarks/refractory_physics/README.md`):
  three runs of each Cr-containing cell, NM, FM and two-sublattice (B2) AFM. The signs come from
  the same sublattice colouring as the round-0 labels (`finetune_round0.start_moments`). In
  round 1 this is the 300 K run.
- **Above the Néel temperature** (the 1000 K and 1500 K runs, round 2 up to 2000 K, and the campaign
  MD): long-range AFM order is gone. Use disordered local moments: random collinear signs on the
  Cr sites, re-drawn at a fixed interval during the MD. This is the method of Steneteg, Alling and
  Abrikosov, *Phys. Rev. B* **85**, 144404 (2012), doi:10.1103/PhysRevB.85.144404, for paramagnetic
  CrN, with the spin-flip time below. Shulumba et al., *Phys. Rev. B* **89**, 174108 (2014),
  doi:10.1103/PhysRevB.89.174108, use it for the vibrational free energy, which is the QHA case. An NM run is kept next to each
  disordered run. If the predicted sizes collapse, the two runs agree, and that shows the local
  moments vanish at that temperature and volume.
- **Moments follow the atoms**, and directions are stored per frame (`qe_start_mag`) so that a
  sampled frame is labelled by QE from the same pattern.
- **Every sampled frame is relabelled by QE**, which finds the true moments. A wrong pattern
  biases which geometries are sampled, not the labels.

**Spin-flip time: 5 fs** (`md.dlm_spin_flip_fs: 5.0`, set 2026-12-06 from the literature). Every
5 fs the MD draws new random collinear signs on the moment-carrying sites, half of them up, as the
DLM labels do. Positions and velocities are kept, and so is the thermostat noise. The sizes are those
the run started from, and with the moment-size head only the signs enter the model. Sampled frames
carry the pattern they were evaluated at. The AL expansion labels each such frame first in that
pattern (`<id>-md-dlm`, QE started from ±0.10 with the sampled signs), then in the requested
states. A requested state with the same QE start (e.g. the AFM order) is not run twice: the label
carries both ids in `magnetic_state_tags`. Moments on an element without a QE start in
`magnetism.survey.elements` are refused. The option needs `magnetism` in the AL config. The basis:

- Steneteg, Alling and Abrikosov (PRB **85**, 144404, 2012), who introduced the method, scanned
  the spin-flip time from 5 to 100 fs in paramagnetic CrN. The potential energy has a plateau at
  the shortest times and shifts by about 10 meV between 15 and 50 fs. That shift is comparable to
  the 15 meV of a static relaxation in a frozen moment state. Long flip times let the atoms relax
  to the momentary moment pattern, and that spin–lattice correlation is an artefact. They put the
  physical scale, the spin decoherence time, at 20–50 fs for bcc Fe above T_C (spin-dynamics
  simulations of Hellsvik et al., 2008), and somewhat longer for CrN. The flip time must stay
  below it.
- Mozafari, Shulumba, Steneteg, Alling and Abrikosov, *Phys. Rev. B* **94**, 054111 (2016),
  doi:10.1103/PhysRevB.94.054111, concluded from those tests that 5 fs "gives reliable
  description for CrN" and used it with a 1 fs MD step.
- AbdulHameed and Beeler, *Comput. Mater. Sci.* (2025), doi:10.1016/j.commatsci.2025.114115
  (paramagnetic UN), also use 5 fs. They recommend a flip time well below the decoherence time
  for the same reason.

5 fs is therefore on the plateau and below every decoherence estimate. It is a multiple of the
1 fs MD step, as the configuration requires.

**Ordered or disordered:** a run at or below 311 K, the bcc-Cr T_N, uses the ordered NM/FM/AFM
runs; a run above it uses DLM with an NM run next to it. The alloy T_N is not known for this
element set. No HydraGNN MD temperature here lies near 311 K: the ordered runs are at 300 K and the
disordered ones at 1000–2000 K. So the unknown alloy T_N does not change the treatment any run
gets. Only 0-H (60 calcs) trains random-sign states, so the sizes predicted in disordered runs are
the least tested. From round 1 the AL label expansion can add disordered-local-moment labels to
every Cr-bearing geometry it selects (`ALConfig.magnetism.dlm_patterns`, the number of seeded
random-sign patterns per geometry; set by the user from the DFT budget, approved 2026-12-06).
Sample those frames with a higher quota in round 1.

**Second QE start (opt-in, `magnetism.second_start_qe_magnetization: 0.30`).** Each
spin-polarized label (FM, AFM, DLM patterns, the `md-dlm` frames) is run a second time in the
same state, with the same signs, from |starting_magnetization| 0.30 instead of 0.10. Of the two
converged runs the lower-energy one is the label. Both runs are the same collinear state, so the
lower SCF energy is the better solution. The kept frame records both energies
(`magnetic_start_energies_eV`) and which start it is (`magnetic_start_kept`). Only usable runs compete:
finite energy and forces and one moment per site. If only one start is usable, it is the label. The choice of pair:

- 0.10 (about 1.4 µB per Cr site) is the campaign start, as in round 0.
- 0.30 (about 4.2 µB) is near the largest physically possible Cr moment. It is also the upper value
  of the batch-3 sensitivity check. QE allows up to 1.0, but on Cr that is about 14 µB, far
  outside any physical state.
- Batch 3 found no start dependence where the runs converged: Cr54 eq and rat03 ended in the same
  state from ±0.05, ±0.10 and ±0.30 (ΔE 0.00 meV/atom). That covers only pure Cr near
  equilibrium. Alloy, defect and high-temperature frames can have competing low- and high-moment
  solutions, and the second start is the check for them.
- It doubles the DFT cost of the spin-polarized labels, and `loop.max_dft_calculations` counts
  both runs. It is therefore off by default. It is not set for round 1 until the user sizes it
  against the DFT budget.

### Round 2: campaign-like active learning and the final gate

| ID | Set | QE calcs | ≈ GPU-h |
|---|---|---|---|
| 2-A | 128-atom campaign-alloy MD frames, 300–2000 K | ~180 | 11,200 |
| 2-B | Diffusion-path images from HydraGNN NEB: vacancy, solute–vacancy and interstitial paths | ~180 | 2,800 |
| 2-C | Short-range repulsion pairs at 1.2–2.4 Å, for cascades | ~40 | 560 |
| 2-D | Re/Os transmutation and H/He complexes, with Cr magnetic states | ~150 | 2,500 |
| 2-D1 | Re and Os: single substitution in W and the alloy; W–Re, W–Os, W–Re–Os SQS at 1–10 at.%; Re/Os next to a vacancy and a dumbbell | ~60 | — |
| 2-D2 | H: tetrahedral and octahedral interstitial, H–H pairs at 1.5–2.5 Å, H_n·V with n = 1–6 in W and the alloy; H₂ in a box | ~80 | — |
| 2-D3 | He: tetrahedral and octahedral interstitial, He–He pairs and small clusters (He_n, n = 2–6), He_n·V_m with n = 1–6, m = 1–2, in W and the alloy; He atom in a box; a few He_n·V_m bubbles in 128-atom cells | ~100 | — |
| 2-E | Final held-out test: quaternary to senary + campaign composition | ~120 + 4 relaxations | 2,800 |
| | **Round 2 total** | **~670** | **~19,900 (~2,500 node-h)** |

The 128-atom cells of 2-A also use 4×4×4, about 60 GPU-h per NM frame.

2-D1 to 2-D3 detail 2-D; their counts are estimates, not added to the totals yet. Isotopes (H, D, T; ³He, ⁴He) need no separate DFT labels: in the Born–Oppenheimer approximation the energy, forces and stress do not depend on nuclear mass. The mass enters MD and the zero-point and tunnelling corrections to trapping and migration (harmonic frequencies at minima and saddle points, or path-integral MD).

**Fine-tune 3**, then the full qualification gate:
- lattice constant a, B and C_ij;
- phonons and QHA α(T);
- ΔH;
- magnetic state ordering;
- extensivity.

Only a passing checkpoint is used in the campaign.

### Production active learning (campaign, after the round-2 gate)

Config: `campaigns/wtacrvhfmo/al.yaml`. It is separate from the round budget in "Totals". The
numbers below are **proposals** from the measurements and the paper cited in this section. Those
marked "calibrate" must be set from the first cycle. Costs beyond 54 sites are extrapolations.

#### Why labels are collected at several cell sizes

Lupo Pasini, Karabin and Eisenbach (MLST 5, 025015, 2024) trained HydraGNN on 256-atom NiPt
lattices and tested on 864 and 2,048 atoms:
- short-range physics transfers across sizes; the residual error comes from long-range
  interactions;
- adding 10–20 % of data from each larger size removes it, and matches training on the full
  2,048-atom set at about half the training time;
- transfer is one-directional: 864-atom data helps 2,048 atoms, 2,048-atom data does not help 864;
- training cost is linear in atom count.

Limits of that evidence: formation energy only, a classical NiPt potential, no defects, no
magnetism. Whether it holds for DFT W–Ta–Cr–V–Hf–Mo with a moment head is **not established**.
Hence the transfer gate below. Rule: many labels in cheap small cells, fewer in each larger cell,
and a label at a larger size only when the smaller sizes do not already predict it.

#### Tier ladder

Conventional bcc r×r×r cells (2r³ sites). Target W 62.5, Ta 12.5, Cr 6.25, V 9.375, Hf 3.125,
Mo 6.25 at.%. Compare tiers at matched composition and report the composition error.

| Tier (sites) | r | Composition vs target | k-mesh | Runs / cycle | `n_select` | `max_dft_calculations` | Labels / cycle | Share |
|---|---|---|---|---|---|---|---|---|
| 54 | 3 | max error 0.69 at.% | 6×6×6 | 4 (300, 1000, 1500, 2000 K) | 12 | 24 | 96 | 57 % |
| 128 | 4 | exact | 5×5×5 | 4 (same) | 6 | 12 | 48 | 29 % |
| 250 | 5 | error 0.175 at.% | 4×4×4 | 4 (same) | 2 | 4 | 16 | 10 % |
| 432 | 6 | error 0.116 at.% | 3×3×3 | 2 (1000, 2000 K) | 2 | 4 | 8 | 5 % |
| 1,024 | 8 | exact | 3×3×3 | none | | | 0 | 0 % |

- Each selected frame gets two labels: NM plus the sampled DLM pattern above 311 K, NM plus AFM
  at 300 K (`magnetism.states`, `md.dlm_spin_flip_fs`). FM starts are left to rounds 0–2.
- The 1,024-site tier is a benchmark only: its production QE reference uses the owner's 3×3×3.
- Non-cubic 256 (4×4×8) and 512 (4×8×8) are exact in composition and can replace 250 and 432.
- k-mesh rule: about ceil(18 / r) per axis, so the k-point spacing is never coarser than the
  6×6×6 on 54 sites. `kpts` is excluded from `qe_settings_sha256` and stored per frame, so the
  per-tier meshes keep one method signature. Cutoffs and pseudopotentials stay identical.
- There is no per-size quota in the AL code. A tier is one `al run` with the values of its row
  exported (`AL_KPTS`, `AL_N_SELECT`, `AL_MAX_DFT`, `AL_T_K`, `AL_DLM_FS`, `AL_MAG_STATES`).

#### Cost

Measured round-0 wall hours per converged 54-site frame (6×6×6, 180/2160 Ry, 1 GPU per frame):

| State | Frames | Median | Mean | Max |
|---|---|---|---|---|
| NM | 824 | 0.82 | 0.73 | 1.88 |
| AFM | 140 | 4.38 | 3.94 | 10.47 |
| FM | 113 | 2.16 | 3.22 | 10.03 |

Extrapolation, **estimates**: cost scales as k-points × N² to N³ (k-points ≈ k³ / 2).
GPU-h per labelled frame (NM + AFM or DLM, medians) and per cycle:

| Tier | Factor vs 54 | GPU-h / frame | Frames / cycle | GPU-h / cycle |
|---|---|---|---|---|
| 54 | 1 | 5.2 (measured) | 48 | ~250 |
| 128 | 3.3–7.8 | 17–41 | 24 | 410–980 |
| 250 | 6.3–29 | 33–153 | 8 | 260–1,220 |
| 432 | 8.3–66 | 43–343 | 4 | 170–1,370 |
| **Cycle** | | | **84** | **~1,100–3,800** |

- Label counts shrink 12-fold from 54 to 432 sites, but the GPU-h share does not: the large tiers
  cost as much as the small ones. This is the reason for the gate.
- Whether one GPU holds a 432-site frame at 3×3×3 is untested. Measure one frame of each tier
  before the first cycle and replace the estimates.
- Ensemble: four fine-tunes (seeds 0–3) per cycle, 4× the single fine-tune cost. Measure it from
  fine-tune 3.

#### Uncertainty source: seed ensemble

- `acquisition.strategy: ensemble` with `mlip.ensemble_models` (three members) plus the primary:
  four moment-head models (variant magnetic = 2), fine-tuned on identical data from the same
  branch-7 start (`FT_INIT` = BEST6, `FT_SEED=0..3`,
  `deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh`). Only seeds differ.
- Score: force RMS disagreement of the four members, in eV/Å.
- `min_uncertainty_eV_per_A: 0.02` is a start value; **calibrate** to the median disagreement on
  the t054 benchmark after cycle 0. If every candidate is below it the top `n_select` are taken
  anyway, so the threshold alone never stops a run. Stopping is the rule below.
- The loop retrains only the primary. The members are retrained between cycles outside the loop,
  hence `trainer.enabled: false` and `loop.n_iterations: 1`.
- Prerequisite: the four seeds of fine-tune 3 (the round-2 model) exist before cycle 1.

#### Selection

- Frames: Langevin MD, 1 fs, 5,000 steps, `sample_every` 250 (250 fs, about two periods of the
  fastest W-dominated mode near 7 THz). 20 candidates per seed structure.
- Seed structures: at least 8 per run for 54 and 128 sites, at least 4 for 250 and 432
  (at least 80 candidates). Strata, a proposal: 50 % campaign composition, 30 % near-composition
  variants (±3 at.% per element), 20 % sub-systems (quaternary to quinary).
- Diversity (`diversity_filter`): greedy farthest-point on the 118-element composition fraction
  vector plus the score, both weights 1. The weights are not configurable. Composition fractions
  span 0–1 and the score 0.02–0.3 eV/Å, so composition dominates the choice and the score seeds
  it. Per-composition quotas are realised by the seed strata, not by a quota setting.
- Temperatures: 300 K ordered (NM, AFM), 1000 and 1500 K DLM (5 fs) plus NM, 2000 K DLM plus NM.

#### Transfer gate (before labelling at a larger tier)

All five tiers are scored every run (`loop.benchmark_sets` t054 to t1024, frozen, built at
matched composition, disjoint from every training label). In cycle 1, run the tiers in order.
Label tier t+1 only if, for the primary model on benchmark t(t+1), either of these holds:
- force MAE exceeds 1.5× the force MAE on benchmark t(t) and is above 0.01 eV/Å;
- formation-energy MAE exceeds 1.5× that of benchmark t(t) and is above 5 meV/atom.

The 1.5× factor and the floors are proposals, **calibrate** them on the first scores. If tier
t+1 fails the gate in cycle 1, its labels follow the share in the ladder table. If it passes,
its share is halved in the next cycle. Re-check the gate every cycle: adding a smaller-tier
label can never fix a larger-tier error that persists. Tier 1,024 has no labels: if its
benchmark fails the gate at the end, its fix is a one-off 1,024-site label set (the paper's
20 %-from-largest rule), decided by the owner.

#### Stopping

Stop the campaign AL at the first of:
- Budget: 6 cycles, about 6,500–23,000 GPU-h (estimates), and `max_dft_calculations` per run
  (the table).
- Plateau: after retraining the four members, the force MAE and formation-energy MAE on every
  benchmark of t054 to t432 improve by less than 5 % over the previous cycle, in 2 consecutive
  cycles. The 5 % is a proposal.

No code applies the plateau rule. `state.benchmark[name]["metrics"]` in each run's iteration
state (`force_mae_eV_per_A`, `formation_energy_mae_eV_per_atom`) gives the numbers, and the
cycle decision is taken by hand from them. Because the loop does not retrain, the benchmarks of a
run score the models of the **previous** cycle: the plateau is read from the first run of the
next cycle.

#### Cycle

1. Fine-tune the four seeds on all labels so far.
2. For each tier in ascending order, subject to the gate, for each temperature: one `al run` with
   the tier's values (fresh `AL_OUT`).
3. Read the benchmarks, apply the stopping rule, repeat.

Superseded text: the 4×4×4, 100/1200 Ry wording of sections 2 and 5 (and the 4×4×4 and about 60
GPU-h per NM frame of the 128-atom cells of 2-A above) predates the owner's 6×6×6, 180/2160 Ry
decision of 2026-12-05; the decision log is authoritative.

### Totals

| | QE calcs | ≈ GPU-h | ≈ node-h |
|---|---|---|---|
| Pilot | ~20 | ~300 | ~40 |
| Round 0 (0a / 0b) | ~2,270 + 15 relaxations | ~33,100 (16,400 / 16,700) | ~4,100 |
| Round 1 | ~2,700 | ~41,500 | ~5,200 |
| Round 2 | ~670 + 4 relaxations | ~19,900 | ~2,500 |
| **Total** | **~5,660** | **~94,500** | **~11,800** |

## 6. Rationale of the design choices

This section gives the reason for each choice and who made it. The "Set by" column uses:
- **User**: the user imposed it. The time is that of the user's message, in UTC.
- **Agent**: the agent (Claude Code) chose it, and the user did not object. The reason given is the agent's. Unless a measurement or reference is cited, it was not tested.
- **Not recorded**: no reason can be traced. The value is a judgement call, and a later round may revise it.

"Measured" and "Literature" in the reason column point to the evidence. Measurements are in
`docs/hydragnn-stress-and-phonons.md` unless stated. The published studies are in that file's
table *DFT settings against published studies*. On 2026-12-05 04:20–04:24 UTC the user asked
whether the settings are defensible against that literature, and then asked for the table to be
added to the documentation as the justification.

### DFT settings

| Choice | Set by | Reason and evidence |
|---|---|---|
| PBE, no Hubbard U | Agent (campaign QE settings, 2026-12-04) | Literature: all 13 studies use PBE without U for these metals, so the labels stay comparable with published W–Ta–Cr–V–Hf–Mo data |
| PAW pslibrary 1.0.0 with semicore (`spn`, V `spnl`) | Agent (campaign QE settings) | Semicore states matter under compression and for the early 5d metals. Literature: Byggmästar 2021/2025 use `_pv`/`_sv` sets and El Atwani 2023 leaves the p semicore out, so this choice is at the conservative end |
| ecutwfc / ecutrho 100 / 1200 Ry | **User**, 2026-12-05 02:42 ("we should use 100/1200 Ry") | 100 Ry clears every pslibrary suggested cutoff of the element set (largest: wfc 53.8 Ry for Os, rho 645 Ry for V; `docs/quantum-espresso-frontier.md`). Stress converges more slowly with cutoff than energy, and stress is a target. Measured: 80/960 Ry differs from 100/1200 Ry by 3.5 meV/atom and 0.10 GPa on 54-site W. Against 140/1680 (2-atom cells, 2026-12-05): −1.1 to −5.4 meV/atom per element (spread 4.3), stress up to 0.18 GPa (Mo, V, Cr), section 5 *Round-0 k-point and cutoff checks*. The UPF headers on Lux give 54 Ry (Os) and 645 Ry (V) |
| Marzari–Vanderbilt smearing, 0.01 Ry | Agent (campaign QE settings) | Cold smearing keeps the energy close to the zero-smearing value and avoids the negative occupations of Methfessel–Paxton. Literature: 0.01 Ry (0.136 eV) is about the width of the published Methfessel–Paxton 0.1 eV. Not scanned |
| conv_thr 1e-9 Ry, mixing_beta 0.3 | Agent | A tight SCF so that forces and stress are converged labels. A low mixing is used for spin-polarized transition-metal cells. Not scanned, and no failure rate was recorded at other values |
| electron_maxstep 300 (was 200) | **User**, 2026-12-05 ("increase the number of maximum allowed iterations to 300. Do NOT relax the accuracy for converged") | The Cr54 AFM check frames needed 118–150 SCF iterations. conv_thr stays 1e-9 Ry. A frame that still does not converge in 300 iterations is a failed SCF: it is recorded, never used as a label, and not retried with looser settings |
| Settings fixed, not chosen from a convergence scan | Agent | Only spot checks were run: the cutoff check above and the k-mesh check below. One fixed set keeps every frame comparable |
| 4×4×4 on every dataset cell, no k-point correction | **User**, 2026-12-05 08:40, rejecting the agent's 3×3×3 + dense-mesh correction ("can we simply run 4x4x4 for all calculations?") | Measured: on 54 sites, 4×4×4 equals 12×12×12 on the 2-atom cell. For W at −1 % strain that is within 1.0 meV/atom and 0.06 GPa of 24×24×24 (1.5 meV/atom and 0.11 GPa of 18×18×18). A label that needs no correction is computed and stored as one QE run. Cost: about 2.8× the SCF time of 3×3×3. The 6×6×6 check frame (job 462540) tests 4×4×4 on a 54-atom alloy cell |
| 1,024-atom production cells keep 3×3×3 | **User**, 2026-12-05 08:52 (confirming the agent's campaign setting) | A 1,024-atom cell at 3×3×3 samples more finely than a 54-atom cell at 4×4×4 |
| 54-site cells for labels | Agent | Cost: a spin-polarized 54-atom frame takes about 150–190 s per SCF iteration on one GPU, so about 2,300 frames fit in one round. Literature: the published studies use 80–251-atom cells, mostly 128-atom SQS. The comparison table judges 54 atoms enough for training labels, but no 54-vs-128 test has been run here. Larger cells (128 atoms) are kept for the six-element round 2-A, where 54 sites dilute the minority species too far |
| Elements also as 54-site cells | Agent | Same k-point sampling as the alloy frames, so formation energies carry no mesh mismatch |
| Checkpoint/restart for every `pw.x` calculation type | **User**, 2026-12-05 09:04 | A 54-atom spin-polarized frame at 4×4×4 can exceed one job. The Lux builds do not trap SIGTERM, so a frame killed at the wall-time limit saves nothing |
| 900 s checkpoint margin | Agent | Covers finishing the current k-point and writing the restart files. One k-point of a 54-atom frame takes a few seconds (150–190 s per iteration over 36 k-points), so the margin is generous. The margin itself was not measured |
| 24 h jobs, `timeout_sec` 86,400 s | Agent | A long job wastes fewer of the frames that are cut off mid-run (one per GPU per job). It also lets most frames finish in one segment |
| 3,600 s checkpoint segments (`segment_sec`), 48 segments | **User**, 2026-12-05 (chose the short-segment option after round-0 crashes) | `pw.x` writes no restart data during an SCF, so a crash lost the whole run: `r0-bin-W14Cr40-sqs01-rat01-afm` (job 463622) lost 11,245 s. With 1 h segments a crash loses at most one segment. Applies to jobs submitted from a checkout with this change. Round 0: link 1 ran from bc1a8f58 without the cap; links 2–6 and the relax links were resubmitted from 844b89dc on 2026-12-06 and use it (section 5, *Run record*). The relaunch overhead has not been measured |

### Magnetism and references

| Choice | Set by | Reason and evidence |
|---|---|---|
| The alloy contains Cr (not Ti) | **User**, 2026-12-05 06:03 ("It was meant to be Cr (this is why we need to run NM, FM, and AFM DFT calculations)") | It fixes the element set |
| The whole campaign spans NM, FM and AFM (structures, NEB, active learning) | **User**, 2026-12-05 07:19 | Measured: job 461651 (2-atom BCC Cr, 21×21×21, `runs/validation-qe/cr-mag.json`) gives E_AFM − E_NM = +0.1, −9.5, −33.6 and −74.0 meV/atom at a = 2.732, 2.846, 2.903 and 2.960 Å. AFM is lower at and above the equilibrium volume, so labels that are only NM would be wrong for Cr-rich cells |
| NM, FM and AFM for every binary and ternary that contains Cr | **User**, 2026-12-05 08:25 | As above. The magnetic ground state of a Cr-containing alloy is not known in advance |
| Cells with one Cr atom: NM and FM only | Agent | A single moment has no antiparallel partner, so its AFM start equals FM |
| AFM = two-sublattice (B2) pattern | Agent | The commensurate approximation of the Cr spin-density wave, and the state measured in job 461651. In alloys, the B2 colouring is defined on the BCC lattice regardless of where the Cr atoms are |
| Starting magnetization 0.1 | Agent | The same value as `scripts/datasets/qe_protocol_check.py`, which produced the AFM result of job 461651 |
| 0-C FM screen of the Cr-free elements and binaries | Agent | Detects unexpected magnetism at the cost of 15 calcs, not a tripling of every Cr-free set |
| 0-H random-sign starts | Agent | Checks whether frustrated alloys have states below the B2 AFM |
| Magnetic moments become a HydraGNN input; data first, model change afterwards | **User**, 2026-12-05 08:10 | Labels are needed before the input can be trained |
| Formation-energy labels | Agent, prompted by the user's question at 2026-12-05 08:20 about how formation energy is obtained | `E_QE − Σ n_Z ε_Z` removes the large per-element constants from the target |
| Cr reference = BCC AFM; Hf reference = HCP; others BCC NM | Agent | Each reference is the ground state of the element with these settings: Cr from job 461651, Hf being HCP. BCC Hf is also computed because it is the end member of the BCC alloy |
| References selected from the labels (lowest E0 per element), not from a fixed list | Agent | The ground state at these settings is then measured, not assumed. The audit file shows every candidate |
| Method signature = `qe_settings_sha256` of the labels | Agent | `prepare_formation_training_dataset` refuses data and references of different signatures, so one fine-tune cannot mix QE protocols |
| Moment-input cutoff 4.5 Å | Agent | Covers the first three neighbour shells of BCC Cr (2.5, 2.9, 4.1 Å) and stays inside the 5 Å graph radius of BEST6. **Not tuned** |
| The campaign's model is the moment-size-head variant (magnetic 2) in every fine-tune, pre-campaign rounds and active learning | **User**, 2026-12-06 | The user's multi-task design (option (a) below). Variant 1 is not used for this campaign |
| A non-magnetic control variant in each fine-tune | Agent | Separates the effect of the moment inputs from that of the new data |
| Magnetic models evaluated with Cr AFM, against PBE and the campaign's QE | Agent | The PBE Cr B and C_ij are AFM values (`pbe.yaml`), and the QE values use exactly the training settings |
| Moment sizes predicted by a HydraGNN head from the local environment (option (a)), not constrained-moment DFT with dE/dm training (option (b), the mMTP route) | **User**, 2026-12-05 ~20:20 ("let's go ahead with (a)") | The user's own approach. It was first shown to work with HydraGNN in M. Lupo Pasini, P. Zhang, S. T. Reeve and J. Y. Choi, "Multi-task graph neural networks for simultaneous prediction of global and atomic properties in ferromagnetic systems", *Mach. Learn.: Sci. Technol.* **3**, 025007 (2022), doi:10.1088/2632-2153/ac6a51. That paper trained one HydraGNN (PNA layers, hard parameter sharing) to predict the mixing enthalpy, the charge transfer per atom and the magnetic moment per atom of FePt from 28,033 LSMS configurations. Learning the moments together with the enthalpy lowered the enthalpy error compared with learning it alone. Option (b) needs extra constrained-moment DFT for every frame, and option (a) reuses the moments the round-0 labels already contain. The agent's earlier note calling (a) "our own idea, no precedent found" was wrong and is corrected here. Design and limitations: section 6, *Moment-size head* |

### Sampling

| Choice | Set by | Reason and evidence |
|---|---|---|
| Fine-tune HydraGNN before the campaign | **User**, 2026-12-05 07:06 | Measured: the base model fails the qualification gate (job 461898, section 1) |
| Binaries → sparse ternaries → higher order | **User** pointed to Lupo Pasini et al., *Comput. Mater. Sci.* (2025) on 2026-12-05 08:00; the agent derived the rounds from it | That paper's sequence for building a dataset for multicomponent alloys |
| Earlier Nb–Ta–V and Ta–V data not used | **User**, 2026-12-05 08:07 | Different element set and settings |
| Older labels of this campaign not used in any fine-tuning | **User**, 2026-12-05 08:52 | They differ from this protocol in cutoff, k-mesh or correction (section 1) |
| HydraGNN drives the relaxations and MD of rounds 1–2 (not QE relaxations or AIMD, not MACE) | **User**, 2026-12-05 08:18 ("No, I want to use HydraGNN") | The model being fine-tuned is the one sampled from |
| MD moment directions imposed (NM/FM/AFM below T_N; disordered local moments re-drawn above it, plus NM); sizes from the moment-size head | **User** approved the agent's revised proposal, 2026-12-05 ~20:45 | The model is trained only at self-consistent moments for imposed directions, so it cannot choose directions (no dE/dm labels). Above T_N, fixed AFM order is unphysical; disordered local moments are the established MD treatment of a paramagnet (Steneteg et al., PRB 85, 144404, 2012). Re-draw interval 5 fs (2026-12-06, section 5: Steneteg et al. 2012; Mozafari et al., PRB 94, 054111, 2016) |
| Active learning labels only frames sampled at an interval from the trajectories | **User**, 2026-12-05 07:13 | Avoids redundant, correlated frames and the cost of labelling every MD step |
| Random orderings in addition to SQS | **User**, 2026-12-05 08:27 | SQS cells represent only the ideal random alloy. Random orderings add the short-range-order variation that MD will visit |
| SQS objective α = 0 in shells 1 and 2 | Agent | The standard SQS target (Zunger et al., *Phys. Rev. Lett.* 65, 353, 1990). Two shells are what a 54-site cell can constrain |
| Binary compositions 1/54, ¼, ½, ¾, 53/54 | Agent | Dilute limits (solution energies) plus three concentrated points |
| Ternary compositions: equiatomic plus three corner-rich | Agent | Covers the centre and each corner of the ternary triangle with four cells |
| EOS ±3 % (elements), ±2 % (binaries), ±1 % (equiatomic ternaries), linear strain | Agent | Bulk modulus and the volume range of QHA up to high temperature. The amplitudes are **not recorded** as derived from a calculation |
| Elastic strains ±1 % (xx and yz) | Agent | Small enough for the linear regime of C_ij. The same amplitude as the W k-point check |
| Finite displacements ±0.01 Å at five volumes (−2…+2 %) | Agent | 0.01 Å is the usual finite-displacement amplitude (the phonopy default). Five volumes support a QHA fit. Elements only; alloy phonons come from round 1 MD |
| Rattle widths σ = 0.02, 0.05, 0.10 Å | **Not recorded** | Intended to span small to thermal displacements. Not derived from a temperature or a force target |
| 0-I QE vc-relaxations of the x = ½ binaries | Agent | Exact relaxed ΔH, used for the entry check of fine-tune 1 |
| Entry-check thresholds (lattice constants within 1 %, no imaginary phonons, B, C_ij and ΔH within the gate tolerances) | Agent | Section 1: errors of this kind are why the base model cannot drive sampling. The 1 % value is **not recorded** as derived |
| Master seed 20261205, one seeded stream per structure | Agent | Reproducible generation. Adding a structure does not change the others |
| Directory per round and per DFT run | **User**, 2026-12-05 08:56 | Inputs and outputs of different calculations cannot interfere |
| Run names contain the formula | **User**, 2026-12-05 08:59 | Unique, readable names. The rest of the name scheme (section 3) is the agent's |
| This document (naming, setup, DFT settings, calcs per round) | **User**, 2026-12-05 09:00 | Traceability |
| Submit all of round 0 at once | **User**, 2026-12-05 | — |
| Pilot first in every shard, with no separate gate; 8-node groups of 6 chained 24 h jobs; one GPU per frame | Agent, to meet the all-at-once submission | The pilot is labelled first and reviewed while the round continues. One GPU per frame keeps eight frames running per node. Smoke job 462355 measured this setup |
| Round 0 before any MLIP-driven sampling | Agent | The base model fails the gate, so its trajectories cannot be trusted (section 1) |

### Moment-size head

Chosen by the user on 2026-12-05 (table above). The approach is from Lupo Pasini, Zhang, Reeve and
Choi, *Mach. Learn.: Sci. Technol.* **3**, 025007 (2022), doi:10.1088/2632-2153/ac6a51. That
paper was the first to show it with HydraGNN: one message-passing backbone with several heads
learns the global energy and the per-atom magnetic moments together, and the shared training
improves the energy. Code: `backends/mlip/hydragnn_magnetic.py` (`MagneticConditioning`,
`moment_pattern`, `evaluate_with_predicted_moments`), trained by
`finetune_hydragnn_newhead --magnetic-moment-head`, run by variant magnetic = 2 of
`deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh`.

How it works:

1. The input gives each site only a moment direction s_i: +1, −1 or 0 for collinear moments, or a
   unit vector. A pass of the backbone with moments s_i gives node features h_i, and the size head
   gives |m_i| = softplus(MLP(h_i)), so the size depends on the local chemistry, the volume and
   the magnetic order around the site.
2. A second pass with m_i = |m_i| s_i gives the energy. Forces and stress are derivatives of this
   energy, including the dependence through the predicted sizes, so the model stays conservative.
   This matches DFT, where self-consistency makes dE/dm = 0 and the Hellmann–Feynman forces need no
   moment term.
3. Training directions come from the QE starting pattern (`qe_start_mag`). A site whose SCF
   reversed its sign keeps the converged sign. A site started at 0 keeps direction 0; its
   induced moment is trained by step 5 (without it, it is not trained). Without a starting pattern, the DFT moments of the magnetizable
   elements with |m| ≥ 0.1 μB (`--magnetic-sign-threshold`) set the directions. The energy pass
   trains with the DFT sizes along these directions, and a mean-squared size loss over the sites
   with a direction, weighted by `--moment-size-weight` (1.0), trains the head.
4. At inference the requested moments are reduced to their directions, and the calculator
   returns the predicted moments as `magmoms`. A requested size, such as the M of
   `mlip_physics_eval --crystal Cr:bcc:a:afm=M`, is then ignored. Only its sign is used.
5. **Induced moments** (`--magnetic-induced-moments`, record `moment_head.induced`; on for this
   campaign: variant magnetic = 2 and `examples/mlip/hydragnn-walloy-moment-head.yaml`). HydraGNN
   is the surrogate of the DFT, so it reproduces the DFT moment on **every** site and no element
   list is chosen. Round 0 has induced moments up to 0.35 μB on W and 0.40 μB on Mo next to Cr;
   without this step they were set to 0. A site without a direction (any element, or a site
   started at 0) gets m_i = Σ_j Σ_k a_ik φ_k(r_ij) |m_j| s_j: its neighbours' predicted moments
   weighted by invariant coefficients a_i = MLP(h_i) on the radial basis φ_k of the pair
   features, so a moment that collapses (Cr in FM) induces nothing. The form
   rotates with the spins, reverses under m → −m, and vanishes in an NM state. Whether the
   induced moment is parallel or antiparallel to the neighbours is learned from the labels. The
   head starts at zero, so an untrained model keeps the step-4 behaviour. Training: the DFT
   moment vectors of those sites join the size loss (one per-site mean of squared errors, in
   μB²). The energy pass runs at every site's DFT moment, as at inference. The 0.5 μB
   induced-moment refusal (`--magnetic-induced-tolerance`) then no longer applies, because no
   element is left at zero. Tests: `tests/test_hydragnn_induced_moments.py`.

Extensions beyond the 2022 work, which used FePt on a fixed BCT lattice at one volume, with collinear
LSMS moments and no forces: varying volume and strain, forces and stress through the predicted
sizes, and dependence on the imposed magnetic order (NM, FM, AFM). Limitations: the head width
(64), the sign threshold and the loss weight are **not tuned**. The unit tests use a stand-in
backbone (`tests/test_hydragnn_moment_head.py`: conservative forces by finite differences,
time-reversal and spin-rotation symmetry, the NM limit, size dependence on the order). No model
with the head has been trained on Lux yet, and none will be until round-0 labels exist.

## 7. Decision log

| Date | Decision |
|---|---|
| 2026-12-04 | QE settings fixed: PAW pslibrary 1.0.0, 100/1200 Ry, MV 0.01 Ry, no scanning |
| 2026-12-05 | Alloy is W–Ta–Cr–V–Hf–Mo (not Ti); campaign spans NM/FM/AFM |
| 2026-12-05 | Rounds 0/1/2 with binaries → sparse ternaries → higher order; old Nb–Ta–V/Ta–V data not used |
| 2026-12-05 | HydraGNN, not MACE, drives sampling; magnetic moments are inputs |
| 2026-12-05 | Every Cr-containing cell in NM, FM and AFM; random orderings in addition to SQS |
| 2026-12-05 | 4×4×4 on every dataset cell, no k-point correction; 1,024-atom production cells keep 3×3×3 |
| 2026-12-05 | BCC Hf constant corrected to 3.5567 Å (4d315ae7) |
| 2026-12-05 | Older labels excluded from all fine-tuning; jobs producing them cancelled |
| 2026-12-05 | Directory layout and run-naming convention of section 3 |
| 2026-12-05 | Checkpoint/restart on for every `pw.x` calculation type; NEB keeps its staged restarts |
| 2026-12-05 | Round 0 generated as specified in section 5 (2,270 calcs, 954 spin-polarized, + 15 relaxations); starting magnitude 0.1; AFM sign from the ideal cell; NM frames carry zero moments |
| 2026-12-05 | The user asked for all of round 0 to be submitted at once: 8-node 24 h chains behind the smoke test, pilot first in every shard |
| 2026-12-05 | Pending round-0 jobs given `TimeMin=04:00:00` to fit before reservation `ces-dec8` (user approved) |
| 2026-12-05 | Fine-tune path: `finetune_training_set.py` → `job-hydragnn-formation-ft-lux.sh` → AFM-aware evaluation and `gate-magnetic.yaml` (user approved items 1–3; the MD moment policy is a proposal) |
| 2026-12-05 | Smoke test passed on Lux (462355, 462487) after two checker fixes; round 0 queued as 462488–462541 |
| 2026-12-05 | Moment policy for HydraGNN MD (section 5): directions imposed (NM/FM/AFM below T_N, disordered local moments re-drawn above it, plus NM), sizes from the moment-size head. Re-draw interval and alloy switch temperature open |
| 2026-12-05 | After the W-ALLOY-LUX report: round-0 jobs held; k-point check (4/6/8 on W27Mo27, a six-element SQS, Cr54 AFM; jobs 462921–462922) and cutoff check (140/1680 against 100/1200; 462923–462925) submitted from worktree `matsim-agents-checks` (d993d883); scripts in `scripts/datasets/round0_checks/`. Round 0 to be resubmitted with 16 OpenMP threads per frame after the k-point result |
| 2026-12-05 | Moment sizes: option (a), a HydraGNN head predicting them from the local environment, as in Lupo Pasini et al., *Mach. Learn.: Sci. Technol.* 3, 025007 (2022) (user's decision). Implemented as `--magnetic-moment-head` (job variant magnetic = 2); not yet trained on Lux |
| 2026-12-05 | Cutoff check, element cells done (462923 timed out, continued by 462998): 140/1680 − 100/1200 = −1.1 to −5.4 meV/atom, spread 4.3 meV/atom, stress up to 0.18 GPa. Alloy frames and the k-point result pending. User: "we cannot compromise the accuracy", so tolerances are not relaxed; if confirmed, the cutoff is raised, to a value chosen from a scan against a denser reference |
| 2026-12-05 | SCF limit raised to electron_maxstep 300 in `job-finetune-round-lux.sh` (user); conv_thr 1e-9 Ry unchanged. Changes the QE settings fingerprint, so round 0 is labelled afresh at the resubmission. Smoke tests are tests: not re-run, not labels |
| 2026-12-05 | Batch 2 submitted (user: "get them done and submitted immediately"): 180/2160 element cells and W27Mo27 (463341–463344); smearing 0.005/0.020 Ry on the element cells and Cr54 AFM (463345–463352) |
| 2026-12-05 | Batch 3 submitted (user request): Cr54 starting magnetization ±0.05, ±0.10 (reference) and ±0.30 on bcc eq and rat03, FM and AFM, 4×4×4, 100/1200, from worktree `matsim-agents-checks3` (71ce33d5, maxstep 300); jobs 463383–463388 |
| 2026-12-05 | k-point check, first result: the six-element SQS at 4×4×4 differs from 8×8×8 by 16.6 meV/Å (max) and 6.1 meV/Å (RMS) in force, failing the 5 meV/Å rule; 6×6×6 passes (4.1, 1.3). Energy 0.78 meV/atom, stress 0.05 GPa at 4×4×4. W27Mo27 4×4×4 and Cr54 8×8×8 pending. Mesh change is the owner's decision; round 0 stays held. Fixed a `compare_checks.py` bug that had reported zero k-point differences |
| 2026-12-05 | **Owner decision, for every campaign calculation (labels and the 1,024-site production):** cutoff 180/2160 Ry, and k-points no coarser than 6×6×6 on the 54-site cell (\|b_i\|/n_i ≤ 0.1105 2π/Å). Round 0 is regenerated at 6×6×6 (check frame 8×8×8) and 180/2160 (`finetune_round0.py`, `job-finetune-round-lux.sh` defaults); every 100/1200 or 4×4×4 label is superseded, smoke tests excepted. Production settings on branch `dft-cutoff-180-kdensity` (`examples/fusion_bcc_1024/dft-parameterization.md`) |
| 2026-12-05 | **Owner decision, k-points fixed per cell size** (replaces the density wording of the row above): 54-atom (3×3×3 bcc, L 9.48 Å) 6×6×6, n·L 56.9 Å; 1,024-atom (8×8×8 bcc, L 25.28 Å) 3×3×3, n·L 75.8 Å. Every 54-atom frame uses 6×6×6, including the 1,337 of 2,270 round-0 frames whose own n·L is below 57 Å (minimum 48.4 Å, hcp Hf). Set in configuration (`finetune_round0.py` `KPTS`, `examples/fusion_bcc_1024/campaign.yaml` `qe.kpts`), not enforced as a hard stop in code (owner). |
| 2026-12-05 | QE checkpoint segments capped at 3,600 s (`segment_sec`, user's choice after round-0 crashes: `pw.x` writes no restart data mid-SCF, so a crash lost the whole run). A capped stop is relaunched in the same job from its saved state; `max_segments` 48 in the round job. QE settings and their fingerprint unchanged. Applies to submissions from a checkout with this change only |
| 2026-12-05 | Round 0 submitted at the owner's settings (6×6×6, 180/2160 Ry) from job worktree `matsim-agents-round0-k666` (bc1a8f58): jobs 463562–463663, dataset root `runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/`. The held 4×4×4 jobs 462488–462541 were cancelled. Smoke tests not re-run |
| 2026-12-06 | Round 0 moved onto the segment cap (user's go). Running link 1 of the 16 groups was kept. The 84 pending jobs were cancelled and resubmitted with the same chain shape from job worktree `matsim-agents-round0-seg` (844b89dc): label links 2–6 are 464409–464488 and relax links 1–4 are 464489–464492. Fingerprint and pristine `pw.in` unchanged. Scripts in `scripts/datasets/round0/` |
| 2026-12-06 | DLM spin-flip time for HydraGNN MD set to 5 fs (`md.dlm_spin_flip_fs`), from Steneteg et al. (PRB 85, 144404, 2012; 5–100 fs scanned, plateau at short times), Mozafari et al. (PRB 94, 054111, 2016) and AbdulHameed and Beeler (Comput. Mater. Sci., 2025), who use 5 fs. Ordered runs at ≤ 311 K (bcc-Cr T_N), DLM above it; no run temperature is near 311 K (user: decide from the literature and document) |
| 2026-12-06 | Second QE start (`magnetism.second_start_qe_magnetization`, opt-in, not set for round 1): 0.30 (about 4.2 µB, near the largest physical Cr moment, batch-3 upper value) next to the campaign's 0.10; the lower-energy converged run is the label. DLM-MD frames are labelled in their sampled pattern first (user: choose the two starting sizes) |
| 2026-12-06 | Every fine-tune of this campaign uses the moment-size-head model (variant magnetic = 2; training sets built with `--moment-head`); the magnetic-0 control stays, variant 1 is not used. Active-learning fine-tunes use `examples/mlip/hydragnn-walloy-moment-head.yaml` (user's decision) |
| 2026-12-06 | Collapsed ferromagnetic starts are detected (`dft.qe.fm_collapse`: \|total magnetization\| ≤ 0.1 µB/cell on 20 consecutive SCF iterations from iteration 40). Round 0 had 20 Cr-rich FM runs that never converged (8–10 h each, 300 iterations); bcc Cr has no stable FM state (Fawcett 1988) (user: apply the recommended fix). First implemented as a stop with no label (5e43e110) |
| 2026-12-06 | Collapsed FM starts are labels: the moment-size head must learn that FM order dies in those environments (user). A collapsed FM start, and any spin-polarized SCF that reaches `electron_maxstep`, is rerun once from its saved density with `mixing_mode='local-TF'`, `mixing_beta` 0.1 (`dft.qe.scf_fallback`) to the same `conv_thr`. No DFT tolerance changed; settings fingerprint unchanged |
| 2026-12-06 | Round 0 moved onto the FM collapse stop (user's go). Running link 1 of the 16 groups was kept. The 84 pending jobs (464409–464492) were cancelled and resubmitted with the same chain shape from job worktree `matsim-agents-round0-fm` (5e43e110): label links 2–6 are 465065–465144 and relax links 1–4 are 465145–465148. Fingerprint and pristine `pw.in` unchanged. Script `scripts/datasets/round0/resubmit-round0-fmstop.sh` |
| 2026-12-06 | Round 0 stays on 5e43e110 (user: option (a)): links 2–6 and the relaxations run unchanged; the FM starts that collapse in them are stopped without a label. Once the fallback is merged, one extra label link from a new job worktree reruns only the unconverged and collapsed frames (the fallback starts from each frame's saved density); it is submitted after the user's go with a cost estimate |
| 2026-12-07 | Production active learning proposed (`campaigns/wtacrvhfmo/al.yaml`, validated with `al validate-config`): one run per cell-size tier (54, 128, 250, 432 sites; label share 57/29/10/5 %), uncertainty from a four-seed moment-head ensemble, per-tier k-meshes (kpts is outside the method signature), transfer gate on frozen per-size benchmarks, stop at the budget or a 5 % plateau in 2 cycles. Basis: Lupo Pasini et al., MLST 5, 025015 (2024). Numbers are proposals to calibrate; costs beyond 54 sites are estimates |
| 2026-12-08 | Fine-tune 1 started on the 1,460 round-0 frames converged so far, without waiting for the rest (user). Magnetic 2 and control, BEST6 branch-7, node-sum, SiLU, unfrozen. Default lr 3e-5 and 150 epochs (1e-4 diverged, #171). Neither variant passes the entry check: `a` and `B` of W, Mo, Ta, V are right, C11 − C12, phonons and QHA are not, and Cr and Hf are unstable (section 5, *Fine-tune 1 on the partial round 0*) |
| 2026-12-08 | Option 1 of the follow-up (user): re-weight the loss before adding data. Sweep of force weight 1, 3, 10 × stress weight 1, 3, 10 on magnetic 2 (`training/ft1-partial-20261208-weights`, job 470287). The Lux job now gives each variant one GPU and 128 GB (`--gpus-per-node=1 --mem=128G` per step); without it the first step took the whole node and the eight variants ran one by one |
| 2026-12-08 | Loss-weight sweep result (job 470287): no force × stress weighting passes the entry check. The best (10 × 3) doubles C11 − C12 of W and Mo but stays at 40 % of PBE; four of eight variants, including the baseline settings, diverged at 3e-5. The round-0 shear response is a data gap: next are strain-only QE frames for C11 − C12 and C44 per element and Cr/Hf displacement frames (proposal and cost before submission), and the next fine-tune uses 1e-5 or a longer warmup with a baseline in the same job |
| 2026-12-14 | Defects, Re/Os and H/He gas (user): 1-D built early as 110 unrelaxed 54-site frames (1-D0, `round-0-def`, round-0 physics); 2-D detailed as 2-D1 (Re/Os), 2-D2 (H) and 2-D3 (He, He_n·V_m bubbles). Isotopes share the DFT labels |
