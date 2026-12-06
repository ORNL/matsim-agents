# HydraGNN stress, elastic constants, phonons and QHA

This page covers how HydraGNN models compute stress, how the node-head fine-tune trains
on stress, and how to check a model's near-equilibrium physics: equation of state,
elastic tensor, phonons and the quasi-harmonic approximation (QHA). It also records
the findings for the W-alloy node-head models so they can be reproduced.

## Analytic stress

`HydraGNNCalculator` (`backends/mlip/calculator.py`) lists `stress` in
`implemented_properties`. The cell must be periodic in all three directions; otherwise
the calculator raises `PropertyNotImplementedError`.

The network sees geometry only through `get_edge_vectors_and_lengths(pos, edge_index,
edge_shifts)`. Here `edge_shifts` is Cartesian (`cell_shifts @ cell`), and each edge
vector is `pos[dst] - pos[src] + shift`. The calculator applies a symmetric virtual
strain `ε`, with deformation `F = I + ε`, to `pos`, `edge_shifts` and `cell` before the
forward pass, then takes `σ = (1/V) ∂E/∂ε`. This is exact for architectures with no
other geometric input: the PaiNN BEST6 models have no `edge_attr` and no global
attention.

Conventions follow ASE: positive stress is tensile, Voigt order is `xx yy zz yz xz xy`,
units are eV/Å³ (1 eV/Å³ = 160.2177 GPa). Forces still come from the gradient with
respect to the unstrained positions, so asking for stress does not change them.
`TotalEnergyHydraGNNCalculator` passes stress through unchanged, because its per-atom
baseline does not depend on volume.

**Verification.**

- `tests/test_hydragnn_stress.py` checks the stress against central finite differences
  of the energy, using a torch pair potential that has HydraGNN's input contract. It
  also checks that forces are unchanged, that a cubic crystal gives hydrostatic stress,
  and that a non-periodic cell is rejected.
- The real model was checked with `scripts/diagnostics/hydragnn_stress_check.py` on
  `model-warmstart-silu-all` (16-atom bcc W, rattled by 0.03 Å, sheared). The largest
  stress error against finite differences was 8e-6 GPa; the largest force error was
  1e-7 eV/Å.

```bash
python scripts/diagnostics/hydragnn_stress_check.py --logdir MODEL_DIR \
    --element W --lattice bcc --a 3.17 --device cpu --precision fp64
```

**`max_neighbours` must cover the full coordination shell.** The radius graph keeps only
the N closest neighbours of each atom. In bcc, the first five shells inside 5 Å hold
26 atoms. With BEST6's default cap of 20, the cut falls inside an equidistant shell.
On perfect bcc W this gives spurious forces of up to 0.43 eV/Å and non-zero shear
stress. With a cap of 80 the result is symmetric. All node-head models in this
campaign use 80, as does `examples/materials_properties/w_bcc_hydragnn.yaml`.

## Training on stress

`finetune_hydragnn_newhead` takes `stress_weight` (CLI `--stress-weight`, default 0, so
existing runs are unchanged).

- `hydragnn_data._atoms_to_data` attaches `data.stress` (shape 1×3×3, eV/Å³) and
  `data.stress_mask`. The stress is read from `atoms.info["stress"]` (where the AL
  trainer stores DFT stress), or else from the attached calculator. Frames that are
  not fully periodic, or have no stress, are masked out.
- Each batch gets one virtual strain per graph. The predicted stress is
  `virial / |det(cell)|`, and the loss term is
  `stress_weight · MSE(σ_pred/s, σ_DFT/s)` over the labelled frames only. Here `s` is
  the RMS of the labelled training stresses, with a floor of 1e-3 eV/Å³.
- Training fails if `stress_weight > 0` and no training frame has a stress label. The
  run records `stress_weight`, `s_scale` and `n_train_stress_frames` in the cost
  report, and `stress_weight` and `s_scale` in `newhead.json`.
- Tests: the batched virial matches finite differences for each graph of a mixed
  W/Mo batch; the loss is zero at the true stress and ignores unlabelled frames.

## Physics evaluation

`scripts/diagnostics/mlip_physics_eval.py` runs these checks for each crystal:

1. Relaxes the cell (FrechetCellFilter + BFGS).
2. Fits a Birch–Murnaghan E(V), giving `B_EOS` and the fit RMS.
3. Computes the elastic tensor with the engine's `compute_elastic_tensor`, using
   strain amplitudes 0.25/0.5/1% and relaxing ions when the cell has more than one
   atom. The amplitude-spread and residual-stress checks apply.
4. Computes ASE finite-displacement phonons at two displacement sizes (a linearity
   check). It reports frequencies at the special points, and the minimum and maximum
   on a Γ-free Monkhorst–Pack mesh.
5. Runs QHA with the engine's `quasi_harmonic` over a set of volumes, giving α(T),
   B(T) and Cp(T).

```bash
python scripts/diagnostics/mlip_physics_eval.py --mlip-config mlip.yaml \
    --crystal W:bcc:3.165 --crystal Hf:hcp:3.19:1.58 --reference refs.yaml --out eval.json
```

The evaluation applies no thresholds. `scripts/diagnostics/mlip_qualification_gate.py`
turns its output into a pass/fail verdict. The limits are in
[benchmarks/refractory_physics/gate.yaml](../benchmarks/refractory_physics/gate.yaml),
whose header gives the rationale for each. They apply to the PBE reference:

- a within 1%.
- B, C11 and C12 within 15%; C44 within 20%. C12, C13 and C44 also pass within 10 GPa,
  for small moduli such as V C44.
- α_L(300 K) within 25%.
- Internal checks:
  - relaxation converged, with residual stress ≤ 0.1 GPa;
  - E(V) fit RMS ≤ 1 meV/atom;
  - B_Voigt within 10% of B_EOS;
  - the elastic tensor mechanically stable and converged;
  - phonons stable on the dense mesh, and linear within 0.1 THz;
  - QHA gives α at 300 K;
  - for HydraGNN, the extensivity gate passed.
- The required properties (a, B, C11, C12, C44) fail when they are missing.
- Cr is gated on the non-magnetic lattice constant only, because its PBE B and Cij are
  for the AFM state.

A model must pass this gate before it drives the MLIP campaign stages: host properties,
SRO Monte Carlo, cascades and defect NEB.

```bash
python scripts/diagnostics/mlip_qualification_gate.py --physics-eval eval.json \
    --extensivity extensivity-gate.json --element W --element Ta --out qualification.json
```

It writes every check (value, limit, passed) and exits 1 when any check fails. With
`NODEHEAD_REFERENCE=…/pbe.yaml`, `job-hydragnn-nodehead-lux.sh` runs the gate after each
evaluation and writes `eval-<name>/qualification.json`. A model that does not qualify
is recorded as a result; the job itself does not fail.

## Findings: W-alloy node-head models (2026-12-04)

Settings: bcc W, CPU, fp64, `max_neighbours` 80, 3×3×3 phonon supercell, 4³ mesh. The
phonon numbers are a coarse screen.

| model | a0 (Å) | B_EOS (GPa) | C11 / C12 / C44 (GPa) | B_Voigt (GPa) | E(V) rms (meV/atom) | phonons |
|---|---|---|---|---|---|---|
| BEST6 (graph readout) | 3.239 | 106 | 275 / 304 / 17 | 294 | 1.8 | imaginary |
| warmstart-long-v2 (ReLU) | 3.162 | 915 | 3010 / 2631 / 127 | 2758 | 14 | stable, too stiff (N up to 11.3 THz) |
| warmstart-silu-all | 3.171 | 596 | 1008 / 728 / 25 | 821 | 1.6 | imaginary (min −4.5 THz); not linear in displacement size (3 THz) |
| frozen-silu-all | 3.131 | 1585 | 3348 / 2948 / 141 | 3082 | 36 | imaginary |

Reference values for W ([benchmarks/refractory_physics](../benchmarks/refractory_physics/README.md)):

| reference | a (Å) | B (GPa) | C11 / C12 / C44 (GPa) | phonons |
|---|---|---|---|---|
| PBE | 3.184 | 301.6 | 521 / 195 / 147 | — |
| experiment | 3.1613 (0 K) | 327.5 | 532.6 / 205.0 / 163.1 | H 5.50, N 6.75, P 5.54 THz |

What this shows:

- Every model gets the lattice constant to within about 2%, but no model has the
  right curvature. Bulk moduli are off by a factor of 0.3–5. C12 > C11 or C44 ≪ C11
  (Born-unstable or close to it). The phonons are imaginary or too stiff.
  B_EOS ≠ B_Voigt is a further sign that the energy surface is not consistent near
  the minimum.
- BEST6 also gives an energy per atom that depends on supercell size, because of its
  graph-level readout. The node-sum heads are extensive.

**Root cause: the training data does not cover near-equilibrium volumes.** The 380
pure-W frames in the OMat24 subset all have V/atom ≥ 15.86 Å³, and the equilibrium is
about 15.85 Å³. The median is 17.6 Å³, and only 45 frames lie near equilibrium. There
is no compressed W. MPTrj (W 34, Mo 24, Ta 67 frames) and Alexandria (about 25 frames
each) have at most one frame below 0.97·V0. None of the datasets on Orion carry stress
labels. So nothing constrains the second derivatives that determine B, C_ij, the
phonons and QHA. Changing the activation (SiLU instead of ReLU) removes the kinks, but
it cannot add missing curvature information.

**Next step:** a targeted PBE (QE) dataset for W, Mo, Ta, V, Cr and Hf with energy,
force and stress labels:

- EOS volumes at ±3–6%.
- Six-component elastic strains at ±0.5% and ±1%.
- Rattled 54-atom supercells at several volumes.

This data is then mixed with the OMat24 subset, and the model is fine-tuned with
`--stress-weight`.

## Near-equilibrium QE dataset: cost and k-points (2026-12-04)

`scripts/datasets/near_equilibrium_qe.py` builds, labels and collects this dataset. Each
element has EOS frames, elastic strains, rattled 3×3×3 supercells (54 atoms for bcc) and
small OMat24 anchor frames. On Lux, the job `deployments/lux/jobs/job-near-eq-qe-lux.sh`
labels frames of up to 16 atoms on CPU cores and the supercells on GPUs, one GPU per frame.
Running one frame across two GPUs hung, so it is not used.

**QE settings (fixed 2026-12-04).** The labels use PAW pslibrary 1.0.0, 100/1200 Ry, mv
smearing 0.01 Ry and conv_thr 1e-9 Ry. These are the job's defaults. On Frontier,
54-site W at 80/960 Ry was 3.5 meV/atom and 0.10 GPa away from 100/1200
(`point_defects_followup_cutoff`). The W and Ta labels made at 80/960 were therefore
replaced; the 100/1200 labels go to `runs/near-eq-qe-100`. The cutoff and smearing are
fixed choices; they were not chosen from a convergence scan. The fixed 3×3×3 k-mesh is for the 1,024-atom production cells (`examples/fusion_bcc_1024`). Label and validation cells use a k-spacing: 0.22/Å for the 54-atom frames, which also gives 3×3×3, and denser meshes for the small cells.

**Cost.** One 54-atom W supercell on one MI355X at a 3³ mesh (14 k-points) takes 1 h 40 min:
SCF 3410 s, forces 533 s, stress 1994 s. At 4³ one SCF iteration takes about 350 s, and
27 iterations are needed: the SCF alone is about 2.8 times as expensive. The default spacing (0.11/Å)
would give 6³.

**k-point error.** A supercell of n cells at mesh m samples the Brillouin zone like the unit
cell at n·m. Measured for W at −1% strain (2-atom cell, QE CPU, ecutwfc 80 Ry):

| mesh | E (eV/atom) | σ_h (GPa) |
|---|---|---|
| 9³ | −10343.86168 | −8.30 |
| 12³ | −10343.87722 | −7.94 |
| 18³ | −10343.87575 | −7.83 |
| 24³ | −10343.87621 | −7.88 |

E(9³) − E(12³) = 15.5 meV/atom, against 14.9 meV/atom for the 54-atom supercell between 3³
and 4³. So the unit cell reproduces the supercell's k-point error, and 18³ is converged to
about 0.5 meV/atom and 0.05 GPa. The 3³ error is too large to leave in, because the EOS and
elastic frames are labelled at 18³.

**Correction.** `build --rattle-kspacing 0.22` labels the supercells at 3³ and appends a pair
of reference unit cells per rattle strain: one at the folded coarse mesh (9³) and one at the
`--kspacing` mesh (18³). They come after all other frames, so the existing frame ids and
fingerprints stay the same. `collect` adds `N·(e_dense − e_coarse)` (per-atom energies of
the pair) and `σ_dense − σ_coarse` to each rattled frame, and records the shift in
`kpoint_correction_eV` and `kpoint_correction_stress_eV_per_A3`. It leaves the reference
cells out of the output, and holds back a rattled frame whose references are not labelled
yet. Forces are not corrected. For W the shifts (dense − coarse) are:

| rattle strain | ΔE (meV/atom) | Δσ_xx / Δσ_yy / Δσ_zz (GPa) |
|---|---|---|
| linear −1% | −14.07 | 0.47 / 0.47 / 0.47 |
| linear 0 | −12.91 | 0.31 / 0.31 / 0.31 |
| linear +1% | −12.06 | 0.25 / 0.25 / 0.25 |
| sheared 1 | −12.98 | 0.86 / 0.33 / −0.12 |
| sheared 2 | −12.60 | 0.61 / 0.38 / −0.06 |
| sheared 3 | −12.97 | 0.48 / 0.30 / 0.22 |

The shift varies by 2 meV/atom and up to 0.6 GPa across strains, so a constant energy offset
would not remove it. The 12 reference cells per element take a few minutes on one CPU node.

An 18³ EOS of the 2-atom cell gives σ_h = 0 at a0 ≈ 3.177 Å (PBE reference 3.184 Å).

## Campaign-material labels: alloy, Re/Os and H/He (2026-12-04)

The near-equilibrium dataset above covers pure W and pure Ta only, and the validation sets add
W–X pairs and small random cells. The campaign material is the six-element alloy
(`examples/fusion_bcc_1024`) with Re/Os transmutation products and H/He gas. A model trained
on W/Ta cannot be trusted there, so `scripts/datasets/alloy_gas_labels.py build` makes training
frames for it. It writes the `near_equilibrium_qe.py` format, so the same `label` and `collect`
stages and the same QE protocol (100/1200 Ry, mv 0.01 Ry) apply:

| family | frames | content |
|---|---|---|
| `alloy` | 56 | 4 random 54-site orderings at the campaign composition (W34 Ta7 V5 Cr3 Mo3 Hf2) at the Vegard PBE constant 3.162 Å (see the note below the table): EOS ±2 %, rattles at 3 volumes; the 6 Voigt strains ±1 % on one ordering |
| `transmutation` | 20 | Re1, Re3, Os1, Os2, Re2Os1 on W sites of pure W and of one alloy ordering, unrattled and rattled |
| `gas` | 46 | in pure W and in one alloy ordering: bulk; He and H tetrahedral and octahedral; V1, V1He1, V1He2, V1H1, V1H2, V1He1H1, 1NN V2He2; unrattled and rattled |
| `gasref` | 4 | H2 at 0.70/0.75/0.80 Å and an isolated He atom in a 10 Å box, Gamma point |
| `kref` | 214 | k-point reference unit cells, below |

Note on Hf. The set above was built when `A_PBE["Hf"]` in `validation_sets.py` was 3.2027 Å. That
value is the HCP `a` from `benchmarks/refractory_physics/pbe.yaml`, but the generators use it as a
BCC constant. A BCC cell at 3.2027 Å has 16.4 Å³/atom, while PBE HCP Hf has 22.5 Å³/atom, so the
Hf contribution to the Vegard constant was too small. `A_PBE["Hf"]` is now the BCC constant at
the HCP atomic volume, `(2·V_hcp)^(1/3)` = 3.5567 Å. This changes:
- the campaign Vegard constant: 3.162 → 3.178 Å;
- every Hf-containing cell built from `A_PBE` in `validation_sets.py`: the W–Hf mixing pair, the
  Vegard random cells, and the Hf collision cells.

Frames already built or labelled keep their old geometry, and a rebuild gives new frame
fingerprints. The round-0 QE EOS of BCC Hf will replace the equal-volume estimate.

The 54-site cells use the fixed 3×3×3 mesh. They are put on the 18³ mesh of the pure-element
labels as described above, with one change for mixed cells: each frame names one reference pair
per metal element present, at the frame's own lattice constant and strain, and `kref_terms` weights each pair by
that element's fraction among the metal atoms. `collect` then adds
`N·Σ_X w_X (e_dense − e_coarse)_X` and the matching stress. For the alloy this is an
approximation: the k-point error of the mixture is taken as the composition-weighted error of
the pure elements in the same cell, and H/He atoms take the host's correction. It has not been
checked against an alloy supercell at a denser mesh.

The 122 supercell frames at about 1 h 40 min each on one GPU are about 200 GPU-hours. They are labelled
on several nodes at once with `SHARD=i/n` (`job-near-eq-qe-lux.sh`; each job takes frames
i, i+n, …), with `EXTRA_ELEMENTS="Re Os H He"` for the added pseudopotentials, and collected
once at the end. Not treated: magnetism (all cells run spin-unpolarized, an approximation for
the Cr-containing cells), relaxed defect geometries (all single points), and validation of the
gas energetics (solution, binding and migration energies against DFT), which comes after the
retrain.

Submitted on Lux as jobs 461626–461631 (`SHARD=0/6` … `5/6`) from a separate worktree at
72b7311b, data root `runs/alloy-gas-labels`.

Running the unit tests on Lux: load `gcc/14.4.0` (with the module line used by the job scripts)
before `pytest`. Without it, the venv's `adios2` wheel fails to import (`GLIBCXX_3.4.32` not
found in the system libstdc++), and `test_hydragnn_node_sum_head.py` and
`test_gpu_qualification.py` report 6 failures and 6 errors. With the module loaded they pass, and
the rest of the suite passes either way (5577 passed, 21 skipped).

## DFT settings against published studies (2026-12-04)

The QE settings are fixed choices (above). This section compares them with the settings of 13
published DFT studies of refractory multi-principal-element alloys and of H, He, Re and Os in
W, WMoTaNbV and pure tungsten. The table of those studies was compiled by the project team and
is not reproduced here. The figures below come from rows 1–7 (the concentrated refractory alloys):
Byggmästar et al. 2021 and 2025, El Atwani et al. 2023, Zhao 2020, Roy et al. 2022,
Zhang et al. 2026 (preprint) and Zhang et al. 2025. All 13 use VASP with PBE (PW91 in one),
and none uses DFT+U.

| setting | this work | published range | assessment |
|---|---|---|---|
| functional | PBE | PBE in 12 of 13, PW91 in 1 | same as the field |
| Hubbard U | none | none in any of the 13 | same |
| semicore | pslibrary spn (spnl for V): s and p semicore in valence | `_pv`/`_sv` (Byggmästar 2021, 2025); p semicore left out (El Atwani 2023); not stated elsewhere | at the conservative end, the same level as the most explicit studies |
| plane-wave cutoff | 100 Ry wavefunction (≈1360 eV) / 1200 Ry density | 230–520 eV (VASP) | the numbers are not comparable across codes and PAW sets. The relevant benchmark is pslibrary's suggested cutoffs for these elements (about 40–60 Ry), which 100 Ry is well above. Stress (Pulay stress) converges more slowly with cutoff than energy does, and stress is a training target here. Measured: 80/960 Ry is 3.5 meV/atom and 0.10 GPa away from 100/1200 for 54-site W |
| smearing | Marzari–Vanderbilt, 0.01 Ry (0.136 eV) | Methfessel–Paxton, 0.1 eV (Byggmästar 2021, 2025; Zhao 2020; Zhang 2025); others not stated | the same width; MV cold smearing avoids MP's negative occupations |
| k-points, production | 3×3×3 on the 1024-atom cells, ≈0.08 Å⁻¹ (2π included) | ≤0.15 Å⁻¹ (Byggmästar); 3³ on 128 atoms ≈0.17 Å⁻¹ (Zhao, Zhang 2026); 2³ on 128 atoms ≈0.25 Å⁻¹ (Zhang 2025) | denser than all of them |
| k-points, 54-atom labels | 3×3×3 (≈0.22 Å⁻¹), plus a dense-mesh correction from reference unit cells at 18³ | as above | the raw mesh lies within the published range but is coarser than Byggmästar's 0.15 Å⁻¹. Byggmästar is the closest precedent, because it also produced MLIP reference data. The energy and stress correction described above brings the pure-element frames to the converged mesh; for the alloy it is an approximation (see below) |
| spin | non-polarized | non-polarized (Byggmästar 2025, Zhao 2020, Zhang 2025); not stated elsewhere. Byggmästar 2025 found magnetic CrV only 10 meV/atom below non-magnetic; in Zhao 2020 the moment vanished in a spin-polarized test of VTaCrW | supported by the literature for the dilute alloy. Not for pure Cr: the Cr test (job 461651) puts AFM bcc Cr 9.5 meV/atom below non-magnetic at a = 2.846 Å, above the 5 meV/atom tolerance (see open point 2) |
| supercells | 54 atoms (labels); 1024 atoms (production) | 128-atom SQS/random cells (Zhao, Zhang 2025, Zhang 2026); 80–160 (Roy); 251 for interstitials (Byggmästar 2021) | 54 atoms is enough for training labels. Defect energies from the 54-atom gas and vacancy frames are not converged formation energies; the 1024-atom cells are used for those |
| composition | W–Ta–Cr–V–Hf–Mo | W–Ta–Cr–V–Hf (El Atwani 2023) | Cr follows El Atwani 2023. Confirmed by the user on 2026-12-05: Cr, not Ti (a project email naming Ti was a typo). Cr is why NM, FM and AFM starting states are computed |

**Open points.**

1. **Alloy k-point correction.** It assumes the mixture's k-point error is the
   composition-weighted error of the pure elements. A single 54-atom alloy cell at 4³ against
   3³-plus-correction would test this. The settings themselves would not change.
2. **Magnetism.** Job 461651 (`runs/validation-qe/cr-mag.json`; 2-atom bcc Cr, same QE
   protocol, non-magnetic against antiferromagnetic):

   | a (Å) | E_AFM − E_NM (meV/atom) |
   |---|---|
   | 2.732 | +0.1 |
   | 2.789 | AFM SCF not converged |
   | 2.846 | −9.5 |
   | 2.903 | −33.6 |
   | 2.960 | −74.0 |

   At the scanned point nearest the non-magnetic minimum (2.846 Å), AFM is 9.5 meV/atom lower,
   so the check reports `AFM_MATTERS` (tolerance 5 meV/atom) and exits 1; that exit is why Slurm
   shows the job as FAILED. The gap grows with volume, so non-magnetic labels for pure Cr miss the
   ground state and give it a lattice constant that is too small. This is a statement about pure
   Cr. In the campaign cells Cr is 3 of 54 sites (5.6 %), and the published alloy tests (Byggmästar
   2025, Zhao 2020) found moments that are small or vanish. Even if every Cr kept the pure-Cr
   gain, the error would average about 0.5 meV/atom over the cell. It has not been measured in
   an alloy cell: one spin-polarized 54-site alloy frame against its non-magnetic label would
   settle it. Pure-Cr frames (validation W–Cr and Cr references) should be read with this
   offset in mind.
3. **Cutoff and k-mesh numbers.** Most of the studies report their cutoff and k-mesh as values,
   not as convergence tests. The comparison above therefore rests on our measured convergence
   (meV/atom and GPa), not on matching their raw values.
