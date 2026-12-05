# HydraGNN fine-tuning dataset for W–Ta–Cr–V–Hf–Mo: protocol, layout and rounds

This document fixes how the DFT dataset is built that fine-tunes HydraGNN before the
W–Ta–Cr–V–Hf–Mo campaign. Every calculation in the dataset must be traceable to this document.
- If a setting here changes, the change is a new commit to this file.
- Calculations already run keep the commit they were run under.

Status (2026-12-05): the layout, naming convention, DFT settings and round plan are fixed. The
round-0 generator and the magnetic labelling and collection code are not written yet. Sections
that describe them are marked **planned**. GPU-hour figures are estimates; the pilot measures the
real cost.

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
| Code | Quantum ESPRESSO `pw.x`, Lux builds `external/quantum-espresso/lux/release/develop_omp5-{gpu,cpu}-47ac73d3` |
| Functional | PBE |
| Pseudopotentials | PAW pslibrary 1.0.0: `W, Ta, Cr, Hf, Mo, Re, Os`: `<El>.pbe-spn-kjpaw_psl.1.0.0.UPF`; `V.pbe-spnl-kjpaw_psl.1.0.0.UPF`; `H, He`: `<El>.pbe-kjpaw_psl.1.0.0.UPF` |
| Hubbard U | none |
| ecutwfc / ecutrho | 100 / 1200 Ry |
| Occupations | smearing, Marzari–Vanderbilt, degauss 0.01 Ry |
| SCF | conv_thr 1e-9 Ry, mixing_beta 0.3, electron_maxstep 200 |
| k-points | **4×4×4 Monkhorst–Pack on every cell**, with no correction of any kind. H₂ and He gas references: Γ point in a 10 Å box |
| Cell size | 54 sites (3×3×3 conventional BCC) unless stated; elements are also run as 54-site cells so all frames have the same k-point sampling; 128-atom cells in 2-A |
| Labels | total energy, forces, stress, per-site magnetic moments, each used as computed |
| Timeout | 21,600 s per calculation segment |
| Checkpoint/restart | on for every `pw.x` run: stop at `min(timeout, job end) − 900 s`, resume in the next job (section 2, *Checkpoint and restart*) |

Values come from `deployments/lux/jobs/job-near-eq-qe-lux.sh` at commit 4d315ae7. The user fixed
them on 2026-12-04, except the k-mesh, which was set to 4×4×4 on 2026-12-05.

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
- **planned**: the starting magnitude follows `scripts/datasets/qe_protocol_check.py`
  (0.1 valence fraction). The pilot confirms that AFM starts stay AFM.
- Each magnetic state is a separate calculation in its own directory (section 3).

### Formation-energy references
HydraGNN is fine-tuned on formation energies `E_QE − Σ n_Z ε_Z`
(`data/formation_training.py`, with the method-signature check). The references ε_Z are:
- Cr: BCC AFM;
- Hf: HCP;
- all others: BCC NM;
- BCC Hf is also computed.

All references are computed in set 0-A with exactly the settings above.

### Lattice constants used to build cells
- The cells use PBE constants from `scripts/datasets/validation_sets.py:A_PBE`, mixed by Vegard's law.
- BCC Hf is 3.5567 Å: the BCC cell with the PBE HCP atomic volume (fixed in 4d315ae7). The
  round-0 equation of state of BCC Hf replaces this estimate.
- With it, the Vegard constant of the campaign alloy W34 Ta7 Cr3 V5 Hf2 Mo3 is 3.178 Å.

### Checkpoint and restart
A 54-atom frame at 4×4×4 can take longer than one 6 h job. Every `pw.x` calculation therefore runs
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

What the engine does (`checkpoint: {enabled: true, margin_sec: 900}` in the QE config):
1. Before each launch it writes the input fresh and adds `max_seconds`. The value is the earlier
   of `timeout_sec` (21,600 s) and the job end (`SLURM_JOB_END_TIME`), minus the 900 s margin.
   The margin covers finishing the current k-point and writing the restart files.
2. If an earlier segment stopped, or was killed after QE had written `tmp/pwscf.save/`, it also
   adds the three restart keys. Without saved state the calculation starts again from scratch.
3. It refuses to resume when the fresh input differs from the one the checkpoint was written
   for. Any change to the structure, k-mesh or QE settings counts. Such a run must move to
   `superseded/` or use a new directory.
4. It refuses an input that already sets `max_seconds`, `restart_mode`, `startingwfc` or
   `startingpot`. It also stops after 20 segments, and will not start a segment with less than
   60 s left.
5. A stopped segment counts as not converged. `label` writes its `result.json` with
   `converged: false` and the note `stopped; rerun the same input to resume`. The next `label`
   job on the same round reruns that frame, which resumes it.

Settings that must stay the same between segments: the QE build is not checked and must not be
changed, while the GPU and CPU slot layout may change. The checkpoint policy is not part of the
settings fingerprint: turning it on does not change the fingerprint of an existing label.

Files added to each run directory (section 3):
- `qe_checkpoint.json`, schema `matsim-qe-checkpoint/1`, with:
  - the SHA-256 of the fresh input;
  - per segment: restart or fresh, `max_seconds`, start and end times, return code, wall time,
    and status (`stopped`, `done`, `failed`);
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

**planned**: one stop/resume check of a real `pw.x` run on Lux, on a small cell with a short
`max_seconds`, before the pilot. It compares the resumed energy with an uninterrupted run.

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
- **planned**: the generator rejects a duplicate `frame_id`, both within the round and against
  every other round's `manifest.json`. It also checks that the formula in the name matches the
  atoms of the structure.

### Rules that keep runs independent and traceable
1. A run directory is written only by its own calculation. No two runs share `tmp/`; each `pw.x`
   gets its own `outdir`.
2. `result.json` stores the SHA-256 of the input structure (numbers, positions, cell, pbc, k-mesh)
   and of the QE settings.
   - `near_equilibrium_qe.py label` already skips a run whose fingerprints match.
   - **planned**: a run whose fingerprints do not match is refused instead of being rerun in place.
3. `manifest.json` records the engine commit of the generator, the random seed and, from round 1
   on, the parent: checkpoint, trajectory, temperature and step.
4. Each sbatch script and its Slurm log are kept in `round-N/jobs/`.
5. Nothing is deleted or moved by hand. Superseded runs go to `superseded/` with a note.
6. Nothing is submitted without the user's approval.

## 4. How each round is run (**planned**)

The labelling path is the existing one, `scripts/datasets/near_equilibrium_qe.py`
(`label` → `collect`), run through `deployments/lux/jobs/job-near-eq-qe-lux.sh`:
- Lux, 1 node and 8 GPUs per job, `--exclusive`, 6 h wall time.
- Cells above 16 atoms run on the GPU build: 8 frames at a time, each with 1 GPU, 1 MPI rank and
  4 OpenMP threads.
- Cells of 16 atoms or fewer run on the CPU build: 8 slots of 12 ranks.
- Concurrent jobs on one round take disjoint frames with `SHARD=i/n`.
- The job script turns on checkpoint/restart (`QE_CHECKPOINT=true`, `QE_CHECKPOINT_MARGIN_SEC=900`).
  If Slurm did not export `SLURM_JOB_END_TIME`, the script derives it from `squeue`.
- A frame that stopped at the job end is resumed by the next job on the same round and shard.
  `label` lists stopped frames among the failed ones, with the note above in their `result.json`.
  A round is finished when `label` reports no failed frames.

What is still to be added:
- a round generator that writes `structures.extxyz`, `manifest.json` and the run directories with
  the names above;
- per-frame magnetic states in `label`, passed as `DFTJobSpec(magnetic_config=...)` as
  `qe_protocol_check.py` already does;
- per-site moments in `result.json` and in the collected training frames (`magmoms`), which the
  HydraGNN magnetic inputs need (`backends/mlip/hydragnn_magnetic.py`).

Per round:
1. **Build:** run the generator for the round, using its own seed. It writes into `round-N/`.
2. **Label:**
   - The pilot runs first.
   - Then the round's sets are submitted as sharded jobs, after approval.
   - Each job's sbatch script and log go to `round-N/jobs/`.
3. **Collect:** run `collect` over `round-N/runs/`, which gives the training frames with energy,
   forces, stress and `magmoms`.
4. **Fine-tune:**
   - `finetune_hydragnn_newhead` from branch-7 (`newhead.json` with `head_index: 7`).
   - Magnetic inputs on.
   - Formation-energy labels.
   - Per-atom energy, force and stress loss.
   - Trained on all rounds so far.
5. **Check:**
   - After round 0: the entry check.
   - After round 1: the held-out higher-order check.
   - After round 2: the full qualification gate.
   - Results are written to the round's README and to this document's history.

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
| One Cr binary SQS in NM/FM/AFM; one random ordering; one ternary; Cr reference in NM/FM/AFM; one Cr-free binary also at 6×6×6 (checks the 4×4×4 energy, forces and stress) | ~20 | ~300 (e.g. 3 nodes × 12 h) |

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

Order:
1. **0a** = A + B + C + D + I, about 16,400 GPU-h. Fine-tune on it, then measure the error on
   ternaries the model has not seen.
2. **0b** = E + F + G + H, about 16,700 GPU-h.

**Fine-tune 1.** HydraGNN with magnetic inputs, trained on formation-energy labels. Before it may
drive round 1 it must pass the entry check:
- lattice constants within 1 %;
- no imaginary phonons;
- B and C_ij within the gate tolerances;
- ΔH within tolerance against the 0-I relaxations.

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
| | **Round 1 total** | | | **~2,700** | **~41,500 (~5,200 node-h)** |

**Fine-tune 2**, then the held-out higher-order check.

### Round 2: campaign-like active learning and the final gate

| ID | Set | QE calcs | ≈ GPU-h |
|---|---|---|---|
| 2-A | 128-atom campaign-alloy MD frames, 300–2000 K | ~180 | 11,200 |
| 2-B | Diffusion-path images from HydraGNN NEB: vacancy, solute–vacancy and interstitial paths | ~180 | 2,800 |
| 2-C | Short-range repulsion pairs at 1.2–2.4 Å, for cascades | ~40 | 560 |
| 2-D | Re/Os transmutation and H/He complexes, with Cr magnetic states | ~150 | 2,500 |
| 2-E | Final held-out test: quaternary to senary + campaign composition | ~120 + 4 relaxations | 2,800 |
| | **Round 2 total** | **~670** | **~19,900 (~2,500 node-h)** |

The 128-atom cells of 2-A also use 4×4×4, about 60 GPU-h per NM frame.

**Fine-tune 3**, then the full qualification gate:
- lattice constant a, B and C_ij;
- phonons and QHA α(T);
- ΔH;
- magnetic state ordering;
- extensivity.

Only a passing checkpoint is used in the campaign.

### Totals

| | QE calcs | ≈ GPU-h | ≈ node-h |
|---|---|---|---|
| Pilot | ~20 | ~300 | ~40 |
| Round 0 (0a / 0b) | ~2,270 + 15 relaxations | ~33,100 (16,400 / 16,700) | ~4,100 |
| Round 1 | ~2,700 | ~41,500 | ~5,200 |
| Round 2 | ~670 + 4 relaxations | ~19,900 | ~2,500 |
| **Total** | **~5,660** | **~94,500** | **~11,800** |

## 6. Decision log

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
