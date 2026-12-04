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
